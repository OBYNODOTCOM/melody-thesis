"""
Phase 1: Data collection and preprocessing (Chapter 3, Section 3.2)
Project: Generating Novel Melodic Content using Deep Learning technologies

Turns the Lakh MIDI Dataset (LMD-full) into fixed-length monophonic melody
segments that the VAE, GAN and VQ-GAN all share.

Pipeline (matches Section 3.2):
  1. Parse each file with pretty_midi; drop files that fail, have no pitched
     notes, or are not entirely in 4/4.
  2. Pick the melody track: drop drums and bass programs (GM 32-39), then take
     the track with the highest mean pitch.
  3. Make it monophonic (keep the highest sounding note = "skyline").
  4. Quantise to a sixteenth-note grid built from the file's own beats, so
     tempo is normalised (each step = 1/4 beat, not a number of seconds).
  5. Cut into non-overlapping 2-bar segments (32 steps) starting on downbeats.
     Drop segments that are >50% silence or have < 4 notes.
  6. Shift each segment by whole octaves into MIDI 48-84 (C3-C6); drop it if it
     cannot fit.
  7. Remove exact duplicate segments, then split 80/10/10 BY FILE with a fixed
     seed, so no song appears in more than one split.

Token scheme (130 classes, as MusicVAE):
  0       = no event (hold the current note, or stay silent)
  1       = note-off
  2..129  = note-on for MIDI pitch 0..127 (token = pitch + 2)

Velocity is discarded. Transposition augmentation (+/-5 semitones) is applied
later, on the fly, to the TRAINING set only - see `transpose_segment()`.

Usage in Colab (after unpacking lmd_full to /content/lmd_full):
    !python preprocess_lmd_melodies.py --lmd /content/lmd_full \
        --out /content/drive/MyDrive/melody_thesis/data/processed
The full run saves its progress in 40 chunks (out/shards). If Colab disconnects,
unpack lmd_full again and rerun the SAME command: finished chunks are skipped.
Delete out/shards only if you change a setting and want to start again.

Quick test on 2,000 files first:
    !python preprocess_lmd_melodies.py --lmd /content/lmd_full --out /content/test_out --max-files 2000
"""

import argparse
import glob
import hashlib
import json
import os
import random
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pretty_midi

warnings.filterwarnings("ignore")  # pretty_midi warns a lot on messy LMD files

# ---------------------------------------------------------------- settings
STEPS_PER_BEAT = 4          # sixteenth notes
BEATS_PER_BAR = 4           # 4/4 only
BARS_PER_SEGMENT = 2
SEG_LEN = STEPS_PER_BEAT * BEATS_PER_BAR * BARS_PER_SEGMENT   # 32 steps
PITCH_MIN, PITCH_MAX = 48, 84                                 # C3-C6
MAX_REST_FRACTION = 0.5
MIN_NOTES_PER_SEGMENT = 4
BASS_PROGRAMS = set(range(32, 40))
MIN_TRACK_NOTES = 16
SPLIT = (0.8, 0.1, 0.1)
SEED = 42

NO_EVENT, NOTE_OFF, NOTE_ON_OFFSET = 0, 1, 2
N_TOKENS = 130


# ---------------------------------------------------------------- helpers
def is_all_four_four(pm):
    """True if the file has no time signature (MIDI default is 4/4) or only 4/4."""
    return all(ts.numerator == 4 and ts.denominator == 4
               for ts in pm.time_signature_changes)


def pick_melody_track(pm):
    """Highest-mean-pitch track that is not drums or bass."""
    best, best_mean = None, -1.0
    for inst in pm.instruments:
        if inst.is_drum or inst.program in BASS_PROGRAMS:
            continue
        if len(inst.notes) < MIN_TRACK_NOTES:
            continue
        mean_pitch = float(np.mean([n.pitch for n in inst.notes]))
        if mean_pitch > best_mean:
            best, best_mean = inst, mean_pitch
    return best


def sixteenth_grid(pm):
    """Step times on a beat-relative 1/16 grid (handles tempo changes)."""
    beats = pm.get_beats()
    if len(beats) < 2:
        return None
    grid = []
    for b0, b1 in zip(beats[:-1], beats[1:]):
        grid.extend(np.linspace(b0, b1, STEPS_PER_BEAT, endpoint=False))
    grid.append(beats[-1])
    return np.asarray(grid)


def skyline_roll(notes, grid):
    """Per-step highest active pitch (-1 = silence) and per-step onset flags."""
    n_steps = len(grid)
    active = np.full(n_steps, -1, dtype=np.int16)
    onset_pitch = np.full(n_steps, -1, dtype=np.int16)
    for note in notes:
        s = int(np.argmin(np.abs(grid - note.start)))
        e = int(np.argmin(np.abs(grid - note.end)))
        e = max(e, s + 1)
        e = min(e, n_steps)
        seg = active[s:e]
        np.maximum(seg, note.pitch, out=seg)
        if note.pitch > onset_pitch[s]:
            onset_pitch[s] = note.pitch
    return active, onset_pitch


def roll_to_tokens(active, onset_pitch):
    """Convert a skyline roll slice to the 130-token event sequence."""
    tokens = np.zeros(len(active), dtype=np.uint8)
    prev = -1
    for t, p in enumerate(active):
        if p >= 0:
            restruck = onset_pitch[t] == p
            if t == 0 or p != prev or restruck:
                tokens[t] = NOTE_ON_OFFSET + p
            else:
                tokens[t] = NO_EVENT
        else:
            tokens[t] = NOTE_OFF if prev >= 0 else NO_EVENT
        prev = p
    return tokens


def fit_pitch_range(tokens):
    """Shift by whole octaves into PITCH_MIN..PITCH_MAX, or return None."""
    pitches = tokens[tokens >= NOTE_ON_OFFSET].astype(int) - NOTE_ON_OFFSET
    lo, hi = pitches.min(), pitches.max()
    if hi - lo > PITCH_MAX - PITCH_MIN:
        return None
    for shift in sorted(range(-48, 49, 12), key=abs):   # smallest shift first (0 if already in range)
        if lo + shift >= PITCH_MIN and hi + shift <= PITCH_MAX:
            out = tokens.copy()
            mask = out >= NOTE_ON_OFFSET
            out[mask] = (out[mask].astype(int) + shift).astype(np.uint8)
            return out
    return None


def process_file(path):
    """Return (path, list_of_segments, reason). reason is None on success."""
    try:
        pm = pretty_midi.PrettyMIDI(path)
    except Exception:
        return path, [], "parse_error"
    try:
        if not any(not i.is_drum and i.notes for i in pm.instruments):
            return path, [], "no_pitched_notes"
        if not is_all_four_four(pm):
            return path, [], "not_4_4"
        track = pick_melody_track(pm)
        if track is None:
            return path, [], "no_melody_track"
        grid = sixteenth_grid(pm)
        if grid is None:
            return path, [], "no_beats"
        active, onset_pitch = skyline_roll(track.notes, grid)

        # start segments on the first downbeat
        downbeats = pm.get_downbeats()
        start = int(np.argmin(np.abs(grid - downbeats[0]))) if len(downbeats) else 0

        segments = []
        for s in range(start, len(active) - SEG_LEN + 1, SEG_LEN):
            a = active[s:s + SEG_LEN]
            if (a < 0).mean() > MAX_REST_FRACTION:
                continue
            tok = roll_to_tokens(a, onset_pitch[s:s + SEG_LEN])
            if (tok >= NOTE_ON_OFFSET).sum() < MIN_NOTES_PER_SEGMENT:
                continue
            tok = fit_pitch_range(tok)
            if tok is not None:
                segments.append(tok)
        return path, segments, (None if segments else "no_valid_segments")
    except Exception:
        return path, [], "processing_error"


def file_split(path):
    """Deterministic split by file name hash (same result on every run)."""
    h = int(hashlib.md5((os.path.basename(path) + str(SEED)).encode()).hexdigest(), 16)
    r = (h % 10_000) / 10_000
    if r < SPLIT[0]:
        return "train"
    if r < SPLIT[0] + SPLIT[1]:
        return "val"
    return "test"


def transpose_segment(tokens, max_shift=5, rng=random):
    """Training-time augmentation: random shift of up to +/-max_shift semitones
    that keeps every note inside PITCH_MIN..PITCH_MAX. Use only on train data."""
    tokens = np.asarray(tokens)
    mask = tokens >= NOTE_ON_OFFSET
    if not mask.any():
        return tokens
    p = tokens[mask].astype(int) - NOTE_ON_OFFSET
    lo = max(-max_shift, PITCH_MIN - p.min())
    hi = min(max_shift, PITCH_MAX - p.max())
    k = rng.randint(lo, hi) if lo <= hi else 0
    out = tokens.copy()
    out[mask] = (p + k + NOTE_ON_OFFSET).astype(tokens.dtype)
    return out


def tokens_to_midi(tokens, path, bpm=100, program=0):
    """Write a token sequence to a MIDI file (for listening / spot checks)."""
    step = 60.0 / bpm / STEPS_PER_BEAT
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=program)
    cur, start = None, 0.0
    for t, tok in enumerate(list(tokens) + [NOTE_OFF]):
        tok = int(tok)
        if tok == NO_EVENT:
            continue
        if cur is not None:
            inst.notes.append(pretty_midi.Note(80, cur, start, t * step))
            cur = None
        if tok >= NOTE_ON_OFFSET:
            cur, start = tok - NOTE_ON_OFFSET, t * step
    pm.instruments.append(inst)
    pm.write(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmd", required=True, help="folder containing lmd_full")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--max-files", type=int, default=None, help="limit for a test run")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--spot-check", type=int, default=50,
                    help="number of random segments to export as MIDI for listening")
    ap.add_argument("--shards", type=int, default=40,
                    help="number of chunks saved along the way (allows resuming)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.lmd, "**", "*.mid"), recursive=True))
    if args.max_files:
        random.Random(SEED).shuffle(files)
        files = sorted(files[:args.max_files])
    print(f"Found {len(files):,} MIDI files")
    if not files:
        print("No MIDI files found. Did you unpack lmd_full.tar.gz into /content this session?")
        return

    # ---- Stage 1: process files in chunks; each finished chunk is saved, so a
    #      Colab disconnection only loses the chunk in progress. Rerun the same
    #      command to resume.
    shard_dir = os.path.join(args.out, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    n_shards = max(1, min(args.shards, len(files)))
    bounds = np.linspace(0, len(files), n_shards + 1).astype(int)
    rel = [os.path.relpath(p, args.lmd) for p in files]

    with Pool(args.workers) as pool:
        for k in range(n_shards):
            shard_path = os.path.join(shard_dir, f"shard_{k:03d}_of_{n_shards:03d}.npz")
            if os.path.exists(shard_path):
                print(f"Chunk {k + 1}/{n_shards} already done - skipping")
                continue
            lo, hi = bounds[k], bounds[k + 1]
            index_of = {files[i]: i for i in range(lo, hi)}
            segs_out, idx_out, reasons_k = [], [], Counter()
            for path, segs, reason in pool.imap_unordered(process_file, files[lo:hi], chunksize=16):
                reasons_k[reason or "kept"] += 1
                for seg in segs:
                    segs_out.append(seg)
                    idx_out.append(index_of[path])
            tmp = shard_path.replace(".npz", ".tmp.npz")
            np.savez_compressed(
                tmp,
                segments=np.stack(segs_out) if segs_out else np.zeros((0, SEG_LEN), np.uint8),
                file_index=np.asarray(idx_out, dtype=np.int64),
                reasons=np.asarray(json.dumps(reasons_k)))
            os.replace(tmp, shard_path)
            print(f"Chunk {k + 1}/{n_shards} saved ({hi:,}/{len(files):,} files processed)")

    # ---- Stage 2: merge chunks in file order (deterministic), remove exact
    #      duplicates and split by file.
    split_segments = {"train": [], "val": [], "test": []}
    split_files = {"train": set(), "val": set(), "test": set()}
    reasons = Counter()
    seen = set()
    duplicates = 0
    for k in range(n_shards):
        d = np.load(os.path.join(shard_dir, f"shard_{k:03d}_of_{n_shards:03d}.npz"))
        reasons.update(json.loads(str(d["reasons"])))
        segs, fidx = d["segments"], d["file_index"]
        for j in np.argsort(fidx, kind="stable"):
            seg, path = segs[j], rel[fidx[j]]
            key = seg.tobytes()
            if key in seen:                    # exact duplicate anywhere
                duplicates += 1
                continue
            seen.add(key)
            split = file_split(path)
            split_segments[split].append(seg)
            split_files[split].add(path)

    arrays = {k: (np.stack(v) if v else np.zeros((0, SEG_LEN), np.uint8))
              for k, v in split_segments.items()}
    np.savez_compressed(os.path.join(args.out, "melody_segments.npz"), **arrays)
    for k, v in split_files.items():
        with open(os.path.join(args.out, f"files_{k}.txt"), "w") as f:
            f.write("\n".join(sorted(v)))

    stats = {
        "files_found": len(files),
        "file_outcomes": dict(reasons),
        "duplicate_segments_removed": duplicates,
        "segments": {k: int(v.shape[0]) for k, v in arrays.items()},
        "files_per_split": {k: len(v) for k, v in split_files.items()},
        "settings": {"seg_len_steps": SEG_LEN, "bars": BARS_PER_SEGMENT,
                     "pitch_range": [PITCH_MIN, PITCH_MAX], "n_tokens": N_TOKENS,
                     "split": SPLIT, "seed": SEED},
    }
    with open(os.path.join(args.out, "preprocessing_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))

    # Spot check of the melody-extraction heuristic (Section 3.2)
    if args.spot_check and arrays["train"].shape[0]:
        spot_dir = os.path.join(args.out, "spot_check")
        os.makedirs(spot_dir, exist_ok=True)
        rng = np.random.default_rng(SEED)
        idx = rng.choice(arrays["train"].shape[0],
                         size=min(args.spot_check, arrays["train"].shape[0]), replace=False)
        for j, k in enumerate(idx):
            tokens_to_midi(arrays["train"][k], os.path.join(spot_dir, f"sample_{j:02d}.mid"))
        print(f"Wrote {len(idx)} spot-check MIDI files to {spot_dir}")


if __name__ == "__main__":
    main()
