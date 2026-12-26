"""
Figure 4.5: one example melody per model as a piano roll (thesis Section 4.3)
Project: Generating Novel Melodic Content using Deep Learning technologies

Draws the exact notes (onsets AND durations, from the token sequences in
checkpoints/<model>/seed1/generated.npz) of one example per model, plus one real
validation melody for comparison, and saves results/figures/fig4_5_example_melodies.png.

Usage in Colab (CPU is enough):
    PROJECT = '/content/drive/MyDrive/melody_thesis'
    !python {PROJECT}/plot_example_melodies.py
    # choose other examples, e.g. melody 2 of the VAE:  --vae 2 --gan 1 --vqgan 0 --real 0
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = "/content/drive/MyDrive/melody_thesis"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import melody_lib as ml   # noqa: E402

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
COLOURS = {"Real melody": "#b07d00", "VAE": "#0a5cff", "GAN": "#d81f19", "VQ-GAN": "#00874c"}


def notes_from_tokens(tokens):
    """(pitch, start_step, length_steps) for each note; a note lasts until the next
    note-on, a note-off, or the end of the 2 bars."""
    out, cur, start = [], None, 0
    for t, tok in enumerate(list(tokens) + [ml.NOTE_OFF]):
        tok = int(tok)
        if tok == ml.NO_EVENT:
            continue
        if cur is not None:
            out.append((cur, start, t - start))
            cur = None
        if tok >= ml.NOTE_ON_OFFSET:
            cur, start = tok - ml.NOTE_ON_OFFSET, t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--real", type=int, default=0, help="index of the validation melody")
    ap.add_argument("--vae", type=int, default=0)
    ap.add_argument("--gan", type=int, default=1)
    ap.add_argument("--vqgan", type=int, default=0)
    args = ap.parse_args()
    P = args.project

    val = np.load(f"{P}/data/processed/melody_segments.npz")["val"]
    sets = [("Real melody", val[args.real])]
    for label, m, i in [("VAE", "vae", args.vae), ("GAN", "gan", args.gan), ("VQ-GAN", "vqgan", args.vqgan)]:
        sets.append((label, np.load(f"{P}/checkpoints/{m}/seed1/generated.npz")["samples"][i]))

    all_notes = [notes_from_tokens(t) for _, t in sets]
    pitches = [p for ns in all_notes for p, _, _ in ns]
    lo, hi = min(pitches) - 1, max(pitches) + 1

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (label, _), notes in zip(axes, sets, all_notes):
        for p, s, d in notes:
            ax.add_patch(plt.Rectangle((s, p - 0.4), d - 0.15, 0.8, color=COLOURS[label]))
        ax.set_xlim(0, 32)
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(0, 33, 4))
        ax.set_xticklabels(["1", "2", "3", "4", "1", "2", "3", "4", ""], fontsize=8)
        ax.axvline(16, color="grey", lw=1.2)
        for b in range(0, 33, 4):
            ax.axvline(b, color="#e5e5e5", lw=0.6, zorder=0)
        pcs = len({p % 12 for p, _, _ in notes})
        rng = (max(p for p, _, _ in notes) - min(p for p, _, _ in notes)) if notes else 0
        ax.set_title(f"{label}\n{len(notes)} notes · {pcs} pitch classes · range {rng} st", fontsize=10)
        ax.set_xlabel("beat (bar 1 | bar 2)", fontsize=9)
    yt = [p for p in range(lo, hi + 1) if p % 12 in (0, 4, 7)]
    axes[0].set_yticks(yt)
    axes[0].set_yticklabels([f"{NAMES[p % 12]}{p // 12 - 1}" for p in yt], fontsize=8)
    axes[0].set_ylabel("pitch")
    fig.tight_layout()
    out = f"{P}/results/figures/fig4_5_example_melodies.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print("Saved", out)
    for (label, _), notes in zip(sets, all_notes):
        print(f"{label:12s}: " + " ".join(f"{NAMES[p % 12]}{p // 12 - 1}({d})" for p, _, d in notes))


if __name__ == "__main__":
    main()
