"""
Phase 2, Model 2: GAN (Chapter 3, Section 3.3; Objective O3)
Project: Generating Novel Melodic Content using Deep Learning technologies

WGAN-GP for 2-bar melodies, built from the SAME blocks as the VAE where possible:
  generator     : 2-layer LSTM (same size as the VAE decoder, from melody_lib),
                  noise z (128-d) -> 32 x 130 logits -> per-step probabilities,
                  which are passed to the critic directly, as in the
                  discrete-sequence model of Gulrajani et al. (2017).
  critic        : 1-D convolutional residual network (5 blocks, kernel 5,
                  416 channels), the critic design of Gulrajani et al. (2017)
                  for discrete sequences. (A bidirectional-LSTM critic is still
                  available with --critic lstm, but was ~10x slower and, with
                  Gumbel-softmax outputs, trained poorly in testing.)
  loss          : Wasserstein loss with gradient penalty, lambda = 10, 5 critic
                  updates per generator update (Gulrajani et al., 2017), as used
                  for MuseGAN (Dong et al., 2018). For speed, the penalty is
                  computed on 128 of the 512 samples, on EVERY critic update.
                  (Applying it only every 4th update - "lazy" regularisation,
                  Karras et al., 2020 - was faster but led to mode collapse in
                  testing: unique melodies fell from 100% to 56%.)
  precision     : mixed precision (float16) for all passes except the gradient
                  penalty, which stays in float32 for numerical safety.
  generation    : each step's token is SAMPLED from the generator's probabilities
                  (as the VAE samples). Taking the most probable token instead
                  gives near-silent melodies, because "hold" is the most common
                  token at almost every step.
  budget        : 50,000 optimiser updates IN TOTAL (critic + generator), the
                  same number of updates as the VAE -> 8,333 generator updates.
  monitoring    : every --val-every generator updates, 2,000 melodies are
                  generated and compared with the validation set:
                  pitch-class histogram overlapping area (OA), share of unique
                  melodies (mode-collapse check), notes per melody.
  selection     : best.pt = highest OA among checks where >= 95% of samples
                  are unique (a collapsed generator cannot be selected).

Resumable: rerun the SAME command after a disconnection.

Usage (GPU):
    !python {PROJECT}/train_gan.py --seed 1
Quick test:
    !python {PROJECT}/train_gan.py --seed 0 --total-updates 1200 --val-every 50 --ckpt-every 100 --out-root /content/gan_test
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import melody_lib as ml

PROJECT = "/content/drive/MyDrive/melody_thesis"


class Generator(nn.Module):
    def __init__(self, noise=128, hidden=512, layers=2, output="softmax"):
        super().__init__()
        self.noise, self.output = noise, output
        self.net = ml.LSTMDecoder(noise, hidden, layers, autoregressive=False)

    def forward(self, z, tau=1.0):
        logits = self.net(z).float()                           # (B, 32, 130)
        if self.output == "gumbel":                            # exact one-hot tokens (straight-through)
            return F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
        return F.softmax(logits, dim=-1)                       # per-step probabilities (Gulrajani et al., 2017)

    @torch.no_grad()
    def generate(self, n, device, greedy=False):
        z = torch.randn(n, self.noise, device=device)
        logits = self.net(z).float()
        if greedy:                                             # most probable token per step
            return logits.argmax(-1)
        # sample each step, exactly as the critic saw it in training (the VAE samples too)
        return torch.distributions.Categorical(logits=logits).sample()


class Critic(nn.Module):
    """Bidirectional-LSTM critic (same block as the VAE encoder)."""
    def __init__(self, hidden=512, layers=2):
        super().__init__()
        self.body = ml.BiLSTMEncoder(hidden, layers)
        self.head = nn.Linear(self.body.out_dim, 1)

    def forward(self, x_onehot):
        _, summary = self.body(x_onehot)
        return self.head(summary).squeeze(-1)


class ResBlock1d(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)

    def forward(self, x):
        return x + 0.3 * self.c2(F.relu(self.c1(F.relu(x))))


class ConvCritic(nn.Module):
    """1-D convolutional residual critic, as used by Gulrajani et al. (2017) for
    discrete sequences (5 residual blocks, kernel 5). Convolutions support the
    second derivative the gradient penalty needs on the fast cuDNN path."""
    def __init__(self, ch=416, blocks=5):
        super().__init__()
        self.inp = nn.Conv1d(ml.N_TOKENS, ch, 1)
        self.blocks = nn.Sequential(*[ResBlock1d(ch) for _ in range(blocks)])
        self.head = nn.Linear(ch * ml.SEQ_LEN, 1)

    def forward(self, x):                                   # x: (B, 32, 130)
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(h.flatten(1)).squeeze(-1)


def gradient_penalty(critic, real, fake, n=None):
    if n is not None and n < real.shape[0]:          # penalty on a random subset of the batch
        pick = torch.randperm(real.shape[0], device=real.device)[:n]
        real, fake = real[pick], fake[pick]
    eps = torch.rand(real.shape[0], 1, 1, device=real.device)
    mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
    if isinstance(critic, Critic):
        # cuDNN LSTMs do not support double backward, so this pass uses the native kernel
        with torch.backends.cudnn.flags(enabled=False):
            score = critic(mix)
    else:
        score = critic(mix)
    grad, = torch.autograd.grad(score.sum(), mix, create_graph=True)
    return ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()


def pitch_class_hist(tokens):
    p = tokens[tokens >= ml.NOTE_ON_OFFSET] - ml.NOTE_ON_OFFSET
    h = torch.bincount(p % 12, minlength=12).float()
    return h / h.sum().clamp(min=1)


@torch.no_grad()
def monitor(gen, val_tokens, n, device):
    gen.eval()
    g = gen.generate(n, device)
    gen.train()
    oa = torch.minimum(pitch_class_hist(g), pitch_class_hist(val_tokens)).sum().item()
    unique = torch.unique(g, dim=0).shape[0] / n
    notes = (g >= ml.NOTE_ON_OFFSET).sum(1).float().mean().item()
    return {"pch_overlap": oa, "unique_frac": unique, "notes_per_melody": notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{PROJECT}/data/processed/melody_segments.npz")
    ap.add_argument("--out-root", default=f"{PROJECT}/checkpoints/gan")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--total-updates", type=int, default=50_000,
                    help="critic + generator optimiser updates (same budget as the VAE)")
    ap.add_argument("--n-critic", type=int, default=5)
    ap.add_argument("--gp-lambda", type=float, default=10.0)
    ap.add_argument("--critic", choices=["conv", "lstm"], default="conv")
    ap.add_argument("--critic-channels", type=int, default=416)
    ap.add_argument("--output", choices=["softmax", "gumbel"], default="softmax",
                    help="what the generator passes to the critic")
    ap.add_argument("--gp-every", type=int, default=1,
                    help="apply the gradient penalty every k critic updates (scaled by k)")
    ap.add_argument("--gp-batch", type=int, default=128,
                    help="samples used for the gradient penalty")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--noise", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=1.0, help="Gumbel-softmax temperature")
    ap.add_argument("--val-every", type=int, default=200, help="in generator updates")
    ap.add_argument("--ckpt-every", type=int, default=400, help="in generator updates")
    ap.add_argument("--monitor-n", type=int, default=2000)
    ap.add_argument("--min-unique", type=float, default=0.95)
    ap.add_argument("--n-generate", type=int, default=1000)
    args = ap.parse_args()

    out = os.path.join(args.out_root, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    ml.set_seed(args.seed)
    device = ml.get_device()
    data = ml.load_segments(args.data, device)
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(args.seed)
    val_tokens = data["val"][torch.randperm(data["val"].shape[0], generator=g_rng, device=device)[:20_000]]

    gen = Generator(args.noise, args.hidden, output=args.output).to(device)
    critic = (ConvCritic(args.critic_channels) if args.critic == "conv" else Critic(args.hidden)).to(device)
    use_amp = device.type == "cuda" and not args.no_amp
    sc_c = torch.amp.GradScaler(device.type, enabled=use_amp)
    sc_g = torch.amp.GradScaler(device.type, enabled=use_amp)
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr, betas=(0.5, 0.9))
    n_g, n_c = ml.count_parameters(gen), ml.count_parameters(critic)
    print(f"GAN trainable parameters: generator {n_g:,} + critic {n_c:,} = {n_g + n_c:,}")
    gen_steps_total = args.total_updates // (args.n_critic + 1)
    print(f"Budget: {args.total_updates:,} updates = {gen_steps_total:,} generator updates "
          f"x ({args.n_critic} critic + 1 generator)")
    ml.write_json(os.path.join(out, "config.json"),
                  {**vars(args), "params_generator": n_g, "params_critic": n_c,
                   "params_total": n_g + n_c, "generator_updates": gen_steps_total})

    gstep, best = 0, -math.inf
    last_path, best_path = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")
    hist_path = os.path.join(out, "history.csv")
    if os.path.exists(last_path):
        ck = ml.load_checkpoint(last_path, device)
        gen.load_state_dict(ck["gen"]); critic.load_state_dict(ck["critic"])
        opt_g.load_state_dict(ck["opt_g"]); opt_c.load_state_dict(ck["opt_c"])
        if "sc_c" in ck:
            sc_c.load_state_dict(ck["sc_c"]); sc_g.load_state_dict(ck["sc_g"])
        g_rng.set_state(ck["gen_rng"].to(g_rng.get_state().device))
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        gstep, best = ck["gstep"], ck["best"]
        print(f"Resumed at generator update {gstep:,} (best OA {best:.4f})")

    stream = ml.batches(data["train"], args.batch, generator=g_rng)
    crit_step, last_gp = gstep * args.n_critic, 0.0
    t0 = time.time()
    run = {"c_loss": 0.0, "w_dist": 0.0, "gp": 0.0, "g_loss": 0.0, "n": 0}
    while gstep < gen_steps_total:
        # ---- critic updates
        for _ in range(args.n_critic):
            real = F.one_hot(ml.augment_transpose(next(stream)), ml.N_TOKENS).float()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                fake = gen(torch.randn(args.batch, args.noise, device=device), args.tau)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                s_real, s_fake = critic(real).float().mean(), critic(fake).float().mean()
            c_loss = s_fake - s_real
            crit_step += 1
            if crit_step % args.gp_every == 0:           # lazy regularisation (Karras et al., 2020)
                gp = gradient_penalty(critic, real, fake.float(), args.gp_batch)   # float32
                c_loss = c_loss + args.gp_lambda * args.gp_every * gp
                last_gp = gp.item()
            opt_c.zero_grad(set_to_none=True)
            sc_c.scale(c_loss).backward()
            sc_c.step(opt_c)
            sc_c.update()
        # ---- generator update
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            fake = gen(torch.randn(args.batch, args.noise, device=device), args.tau)
            g_loss = -critic(fake).float().mean()
        opt_g.zero_grad(set_to_none=True)
        sc_g.scale(g_loss).backward()
        sc_g.step(opt_g)
        sc_g.update()
        gstep += 1
        run["c_loss"] += c_loss.item(); run["w_dist"] += (s_real - s_fake).item()
        run["gp"] += last_gp; run["g_loss"] += g_loss.item(); run["n"] += 1

        if gstep % args.val_every == 0 or gstep == gen_steps_total:
            m = monitor(gen, val_tokens, args.monitor_n, device)
            n = max(1, run.pop("n"))
            row = {"gen_update": gstep, "total_updates": gstep * (args.n_critic + 1),
                   "critic_loss": round(run["c_loss"] / n, 4),
                   "wasserstein_est": round(run["w_dist"] / n, 4),
                   "grad_penalty": round(run["gp"] / n, 4),
                   "gen_loss": round(run["g_loss"] / n, 4),
                   "pch_overlap": round(m["pch_overlap"], 4),
                   "unique_frac": round(m["unique_frac"], 4),
                   "notes_per_melody": round(m["notes_per_melody"], 2),
                   "sec_per_update": round((time.time() - t0) / (args.val_every * (args.n_critic + 1)), 4)}
            ml.append_history(hist_path, row)
            print(row)
            if m["unique_frac"] >= args.min_unique and m["pch_overlap"] > best:
                best = m["pch_overlap"]
                ml.save_checkpoint(best_path, gen=gen.state_dict(), gstep=gstep,
                                   pch_overlap=best, unique_frac=m["unique_frac"], config=vars(args))
            run, t0 = {"c_loss": 0.0, "w_dist": 0.0, "gp": 0.0, "g_loss": 0.0, "n": 0}, time.time()

        if gstep % args.ckpt_every == 0 or gstep == gen_steps_total:
            ml.save_checkpoint(last_path, gen=gen.state_dict(), critic=critic.state_dict(),
                               opt_g=opt_g.state_dict(), opt_c=opt_c.state_dict(),
                               sc_c=sc_c.state_dict(), sc_g=sc_g.state_dict(),
                               gen_rng=g_rng.get_state(), cpu_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                               gstep=gstep, best=best)

    # ---- after training: generate from the selected checkpoint
    samples_path = os.path.join(out, "generated.npz")
    if args.n_generate and not os.path.exists(samples_path):
        if not os.path.exists(best_path):
            print("WARNING: no checkpoint met the uniqueness rule (possible mode collapse); "
                  "using the final generator instead.")
            ml.save_checkpoint(best_path, gen=gen.state_dict(), gstep=gstep, pch_overlap=None,
                               unique_frac=None, config=vars(args))
        gen.load_state_dict(ml.load_checkpoint(best_path, device)["gen"])
        gen.eval()
        torch.manual_seed(1000 + args.seed)
        samples = gen.generate(args.n_generate, device).cpu().numpy().astype(np.uint8)
        np.savez_compressed(samples_path, samples=samples)
        midi_dir = os.path.join(out, "generated_midi")
        os.makedirs(midi_dir, exist_ok=True)
        for i in range(min(20, len(samples))):
            ml.tokens_to_midi(samples[i], os.path.join(midi_dir, f"gan_seed{args.seed}_{i:02d}.mid"))
        print(f"Saved {len(samples)} generated melodies to {samples_path} (20 as MIDI in {midi_dir})")
    print(f"Done. Best pitch-class overlap: {best:.4f}")


if __name__ == "__main__":
    main()
