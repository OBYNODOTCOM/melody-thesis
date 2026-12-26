"""
Shared code for all three models (Chapter 3, Sections 3.2-3.3)
Project: Generating Novel Melodic Content using Deep Learning technologies

Keeps everything the VAE, GAN and VQ-GAN have in common in one place, so the
only thing that differs between models is the latent space and the training
objective (Objective O3):
  - loading the preprocessed 2-bar segments (32 steps x 130 tokens)
  - training-time transposition augmentation (+/-5 semitones, train only)
  - the 2-layer bidirectional LSTM encoder (also the GAN/VQ-GAN discriminator body)
  - the 2-layer LSTM decoder (also the GAN generator body)
  - checkpoint save/resume, parameter counting, MIDI export

Token scheme: 0 = no event (hold/rest), 1 = note-off, 2..129 = note-on pitch-2.
"""

import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_TOKENS = 130
SEQ_LEN = 32
NO_EVENT, NOTE_OFF, NOTE_ON_OFFSET = 0, 1, 2
PITCH_MIN, PITCH_MAX = 48, 84
STEPS_PER_BEAT = 4


# ------------------------------------------------------------------ setup
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("WARNING: no GPU found - training on CPU will be very slow.")
    return torch.device("cpu")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ data
def load_segments(npz_path, device):
    """Load train/val/test token arrays onto the device (the full set is ~34 MB)."""
    d = np.load(npz_path)
    out = {k: torch.from_numpy(d[k].astype(np.int64)).to(device) for k in ("train", "val", "test")}
    print({k: tuple(v.shape) for k, v in out.items()})
    return out


def augment_transpose(batch, max_shift=5):
    """Random +/-max_shift semitone shift per segment, kept inside PITCH_MIN..PITCH_MAX.
    Applied to TRAINING batches only (Section 3.2)."""
    is_note = batch >= NOTE_ON_OFFSET
    pitch = batch - NOTE_ON_OFFSET
    big = torch.full_like(pitch, 10_000)
    pmin = torch.where(is_note, pitch, big).min(dim=1).values
    pmax = torch.where(is_note, pitch, -big).max(dim=1).values
    lo = torch.clamp(PITCH_MIN - pmin, min=-max_shift)
    hi = torch.clamp(PITCH_MAX - pmax, max=max_shift)
    hi = torch.maximum(hi, lo)                      # safety: empty range -> no shift
    span = (hi - lo + 1).float()
    shift = lo + (torch.rand_like(span) * span).floor().long()
    return torch.where(is_note, batch + shift[:, None], batch)


def batches(data, batch_size, generator=None):
    """Endless stream of random training batches."""
    n = data.shape[0]
    while True:
        idx = torch.randint(0, n, (batch_size,), device=data.device, generator=generator)
        yield data[idx]


# ------------------------------------------------------------------ shared networks
class BiLSTMEncoder(nn.Module):
    """2-layer bidirectional LSTM over one-hot tokens (or token probabilities).
    Returns the full sequence of hidden states and a final summary vector."""

    def __init__(self, hidden=512, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(N_TOKENS, hidden, num_layers=layers,
                            batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, x_onehot):                     # (B, T, 130) float
        seq, (h, _) = self.lstm(x_onehot)
        summary = torch.cat([h[-2], h[-1]], dim=-1)  # last layer, both directions
        return seq, summary                          # (B,T,2H), (B,2H)


class LSTMDecoder(nn.Module):
    """2-layer LSTM that emits 32 x 130 logits.
    Conditioning vector `c` sets the initial state and is fed at every step.
    autoregressive=True  -> previous token is also an input (VAE, VQ-GAN decoder)
    autoregressive=False -> no token feedback (GAN generator; outputs soft tokens)"""

    def __init__(self, cond_dim, hidden=512, layers=2, autoregressive=True):
        super().__init__()
        self.layers, self.hidden, self.autoregressive = layers, hidden, autoregressive
        self.init = nn.Linear(cond_dim, 2 * layers * hidden)
        in_dim = cond_dim + (N_TOKENS if autoregressive else 0)
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, N_TOKENS)

    def _state(self, c):
        hc = torch.tanh(self.init(c)).view(c.shape[0], 2, self.layers, self.hidden)
        return (hc[:, 0].transpose(0, 1).contiguous(), hc[:, 1].transpose(0, 1).contiguous())

    def forward(self, c, targets=None):
        """Teacher-forced pass. c: (B, cond_dim) or (B, T, cond_dim); targets: (B, T) tokens."""
        B = c.shape[0]
        state = self._state(c if c.dim() == 2 else c[:, 0])
        c_seq = c[:, None, :].expand(B, SEQ_LEN, -1) if c.dim() == 2 else c
        if self.autoregressive:
            prev = torch.zeros(B, SEQ_LEN, N_TOKENS, device=c.device)
            prev[:, 1:] = F.one_hot(targets[:, :-1], N_TOKENS).float()
            inp = torch.cat([c_seq, prev], dim=-1)
        else:
            inp = c_seq
        h, _ = self.lstm(inp, state)
        return self.out(h)                           # (B, T, 130) logits

    @torch.no_grad()
    def sample(self, c, temperature=1.0):
        """Autoregressive sampling, one step at a time. Returns (B, T) tokens."""
        B = c.shape[0]
        state = self._state(c if c.dim() == 2 else c[:, 0])
        prev = torch.zeros(B, 1, N_TOKENS, device=c.device)
        tokens = []
        for t in range(SEQ_LEN):
            ct = c[:, None, :] if c.dim() == 2 else c[:, t:t + 1]
            h, state = self.lstm(torch.cat([ct, prev], dim=-1), state)
            logits = self.out(h[:, 0]) / temperature
            tok = torch.multinomial(F.softmax(logits.float(), dim=-1), 1)[:, 0]
            tokens.append(tok)
            prev = F.one_hot(tok, N_TOKENS).float()[:, None]
        return torch.stack(tokens, dim=1)


# ------------------------------------------------------------------ checkpoints
def save_checkpoint(path, **state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)               # never leaves a half-written file


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def append_history(path, row):
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write(",".join(row.keys()) + "\n")
        f.write(",".join(str(v) for v in row.values()) + "\n")


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ------------------------------------------------------------------ MIDI export
def tokens_to_midi(tokens, path, bpm=100, program=0, repeats=1):
    """Write tokens to a MIDI file (optionally repeated, e.g. 2x for listening tests)."""
    import pretty_midi
    tokens = [int(t) for t in tokens] * repeats
    step = 60.0 / bpm / STEPS_PER_BEAT
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=program)
    cur, start = None, 0.0
    for t, tok in enumerate(tokens + [NOTE_OFF]):
        if tok == NO_EVENT:
            continue
        if cur is not None:
            inst.notes.append(pretty_midi.Note(80, cur, start, t * step))
            cur = None
        if tok >= NOTE_ON_OFFSET:
            cur, start = tok - NOTE_ON_OFFSET, t * step
    pm.instruments.append(inst)
    pm.write(path)
