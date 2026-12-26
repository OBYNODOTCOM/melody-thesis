"""
Build the audio clips for the blind expert listening test (Chapter 3, Section 3.4.2; Objective O5)
Project: Generating Novel Melodic Content using Deep Learning technologies

Creates a pool of 60 clips, 15 per source:
  human  : real melodies from the TEST split (never seen in training), screened by listening
  vae    : 5 melodies from each of the 3 VAE seeds
  gan    : 5 melodies from each of the 3 GAN seeds
  vqgan  : 5 melodies from each of the 3 VQ-GAN seeds
plus a practice clip T00 (a real melody from the validation split, not used in the ratings).

Selection is random (fixed --seed), not cherry-picked. A melody is eligible only if it passes the
same filters the training data passed (at least 4 notes, at most 50% rest) and, for model output,
is not an exact copy of a training melody. Every clip is rendered identically:
acoustic grand piano (General MIDI program 0), 100 BPM, the 2 bars played twice, velocity 80,
loudness-normalised to -16 LUFS, MP3 at 128 kbps.

Clips are named C01-C60 in a random order, so file names reveal nothing about the source.
The key that maps codes to sources is written to KEY_DO_NOT_SHARE.csv: keep it private.

Outputs in {PROJECT}/listening_test/:
  clips/C01.mp3 ... C60.mp3, clips/T00.mp3   <- upload these to the survey platform
  clips_midi/                                 MIDI versions (same codes)
  human_screening/H01.mp3 ... H30.mp3         human candidates to check by ear
  KEY_DO_NOT_SHARE.csv                        code -> source, seed, index, notes, novelty
  selection.json                              settings used

Human screening (melody extraction picked a real melody in 76% of spot checks):
  1. Run once. Listen to listening_test/human_screening/H01-H30.mp3.
  2. Note any that sound like accompaniment (repeated chords, bass-like lines), not a melody.
  3. Rerun with those codes, e.g.  --reject-human H03,H11,H17
     The first 15 human candidates not rejected are used. Everything else stays identical.

Usage in Colab (CPU is enough):
    !apt-get -qq install -y fluidsynth fluid-soundfont-gm > /dev/null
    !pip -q install pretty_midi
    PROJECT = '/content/drive/MyDrive/melody_thesis'
    !python {PROJECT}/build_listening_clips.py
    !python {PROJECT}/build_listening_clips.py --reject-human H03,H11     # after screening
"""

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

PROJECT = "/content/drive/MyDrive/melody_thesis"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import melody_lib as ml   # noqa: E402

MODELS = ["vae", "gan", "vqgan"]
SOUNDFONTS = ["/usr/share/sounds/sf2/FluidR3_GM.sf2", "/usr/share/soundfonts/FluidR3_GM.sf2",
              "/usr/share/sounds/sf2/default-GM.sf2"]
MIN_NOTES, MAX_REST_FRACTION = 4, 0.5          # same filters as preprocessing (Section 3.2)


# ------------------------------------------------------------------ melody checks
def n_notes(tok):
    return int((tok >= ml.NOTE_ON_OFFSET).sum())


def rest_fraction(tok):
    sounding, rest = False, 0
    for t in tok:
        if t >= ml.NOTE_ON_OFFSET:
            sounding = True
        elif t == ml.NOTE_OFF:
            sounding = False
        rest += not sounding
    return rest / len(tok)


def eligible(tok):
    return n_notes(tok) >= MIN_NOTES and rest_fraction(tok) <= MAX_REST_FRACTION


def bars(tok):
    half = ml.SEQ_LEN // 2
    return [tok[:half].tobytes(), tok[half:].tobytes()]


# ------------------------------------------------------------------ audio
def render(tok, mp3_path, midi_path, sf2, bpm, repeats):
    ml.tokens_to_midi(tok, midi_path, bpm=bpm, program=0, repeats=repeats)
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "x.wav")
        subprocess.run(["fluidsynth", "-ni", "-q", "-g", "1.0", "-r", "44100", "-F", wav, sf2, midi_path],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # 0.3 s of silence before, trailing silence trimmed to 1 s, loudness -16 LUFS, 128 kbps MP3
        af = ("adelay=300|300,"
              "areverse,silenceremove=start_periods=1:start_threshold=-60dB,apad=pad_dur=1,areverse,"
              "loudnorm=I=-16:TP=-1.5:LRA=11")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-af", af, "-ar", "44100",
                        "-ac", "2", "-b:a", "128k", mp3_path], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--per-seed", type=int, default=5, help="clips per model seed (3 seeds -> 15 per model)")
    ap.add_argument("--n-human", type=int, default=15)
    ap.add_argument("--n-human-candidates", type=int, default=30)
    ap.add_argument("--reject-human", default="", help="comma-separated screening codes, e.g. H03,H11")
    ap.add_argument("--bpm", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    sf2 = next((p for p in SOUNDFONTS if os.path.exists(p)), None)
    if sf2 is None or shutil.which("fluidsynth") is None or shutil.which("ffmpeg") is None:
        sys.exit("Missing audio tools. In Colab run first:\n"
                 "  !apt-get -qq install -y fluidsynth fluid-soundfont-gm > /dev/null")

    P = args.project
    out = os.path.join(P, "listening_test")
    clip_dir, midi_dir, scr_dir = (os.path.join(out, d) for d in ("clips", "clips_midi", "human_screening"))
    for d in (clip_dir, midi_dir):
        shutil.rmtree(d, ignore_errors=True)        # rebuild from scratch so no stale clips remain
    for d in (clip_dir, midi_dir, scr_dir):
        os.makedirs(d, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    data = np.load(os.path.join(P, "data/processed/melody_segments.npz"))
    train_set = {r.tobytes() for r in data["train"]}
    train_bars = set()
    for r in data["train"]:
        train_bars.update(bars(r))
    print(f"Training index: {len(train_set):,} melodies, {len(train_bars):,} distinct bars")

    def novelty(tok):
        return {"exact_training_copy": tok.tobytes() in train_set,
                "bars_in_training": sum(b in train_bars for b in bars(tok))}

    pool = []   # dicts: source, seed, index, tokens

    # ---- model clips: random eligible, non-copied melodies from each seed
    for m in MODELS:
        files = sorted(glob.glob(os.path.join(P, f"checkpoints/{m}/seed*/generated.npz")))
        if len(files) != 3:
            print(f"WARNING: found {len(files)} seeds for {m}, expected 3")
        for f in files:
            seed = os.path.basename(os.path.dirname(f))
            s = np.load(f)["samples"]
            picked = []
            for i in rng.permutation(len(s)):
                tok = s[i].astype(np.uint8)
                if eligible(tok) and not novelty(tok)["exact_training_copy"]:
                    picked.append(int(i))
                if len(picked) == args.per_seed:
                    break
            pool += [{"source": m, "seed": seed, "index": i, "tokens": s[i].astype(np.uint8)} for i in picked]

    # ---- human candidates from the test split, screened by ear
    test = data["test"]
    cands = []
    for i in rng.permutation(len(test)):
        tok = test[i].astype(np.uint8)
        if eligible(tok) and tok.tobytes() not in train_set:
            cands.append(int(i))
        if len(cands) == args.n_human_candidates:
            break
    for k, i in enumerate(cands, 1):
        code = f"H{k:02d}"
        mp3 = os.path.join(scr_dir, f"{code}.mp3")
        if not os.path.exists(mp3):
            render(test[i].astype(np.uint8), mp3, os.path.join(scr_dir, f"{code}.mid"), sf2, args.bpm, args.repeats)
    rejected = {c.strip().upper() for c in args.reject_human.split(",") if c.strip()}
    kept = [(f"H{k:02d}", i) for k, i in enumerate(cands, 1) if f"H{k:02d}" not in rejected]
    if len(kept) < args.n_human:
        sys.exit(f"Only {len(kept)} human candidates left after rejection; rerun with "
                 f"--n-human-candidates {args.n_human_candidates + 15}")
    pool += [{"source": "human", "seed": "-", "index": i, "screening_code": code,
              "tokens": test[i].astype(np.uint8)} for code, i in kept[:args.n_human]]

    # ---- practice clip from the validation split
    val = data["val"]
    t00 = next(int(i) for i in rng.permutation(len(val)) if eligible(val[i].astype(np.uint8)))

    # ---- blind codes in random order, render, write the key
    order = rng.permutation(len(pool))
    key_rows = []
    for n, j in enumerate(order, 1):
        c, code = pool[j], f"C{n:02d}"
        render(c["tokens"], os.path.join(clip_dir, f"{code}.mp3"), os.path.join(midi_dir, f"{code}.mid"),
               sf2, args.bpm, args.repeats)
        nov = novelty(c["tokens"])
        key_rows.append({"code": code, "source": c["source"], "seed": c["seed"], "index": c["index"],
                         "screening_code": c.get("screening_code", ""), "notes": n_notes(c["tokens"]),
                         "rest_fraction": round(rest_fraction(c["tokens"]), 3),
                         "bars_in_training": nov["bars_in_training"],
                         "tokens": " ".join(map(str, c["tokens"].tolist()))})
        print(f"  {code} rendered")
    render(val[t00].astype(np.uint8), os.path.join(clip_dir, "T00.mp3"), os.path.join(midi_dir, "T00.mid"),
           sf2, args.bpm, args.repeats)

    with open(os.path.join(out, "KEY_DO_NOT_SHARE.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(key_rows, key=lambda r: r["code"]))
    with open(os.path.join(out, "selection.json"), "w") as f:
        json.dump({**vars(args), "soundfont": os.path.basename(sf2), "practice_clip_val_index": t00,
                   "human_rejected": sorted(rejected), "clips": len(key_rows)}, f, indent=2)

    counts = {s: sum(r["source"] == s for r in key_rows) for s in ["human"] + MODELS}
    print(f"\nPool: {counts}  + practice clip T00")
    for s in ["human"] + MODELS:
        rows = [r for r in key_rows if r["source"] == s]
        print(f"  {s:6s} mean notes {np.mean([r['notes'] for r in rows]):5.2f} | "
              f"mean bars found in training {np.mean([r['bars_in_training'] for r in rows]):.2f} of 2")
    print(f"\nClips:      {clip_dir}  (upload C01-C60 and T00 to the survey)")
    print(f"Screening:  {scr_dir}  (listen to H01-H{len(cands):02d}; reject accompaniment with --reject-human)")
    print(f"Key:        {os.path.join(out, 'KEY_DO_NOT_SHARE.csv')}  (keep private)")


if __name__ == "__main__":
    main()
