"""
RQ2 at clip level (Section 3.4.3): do the per-melody objective scores of the 60 listening clips
agree with how listeners rated them?  Run in Colab, where the private key file and the data are.

Scores, as planned in Section 3.4.3:
  pitch range (semitones), pitch-class entropy (bits), proportion of notes in the best-fitting
  major or minor key, note-length variety (entropy of note lengths, bits), and Hamming distance
  to the nearest training melody (out of 32 steps).
Each is correlated (Spearman) with the mean rating on each criterion; Holm correction across
the five scores within each criterion.

Needs:
  {PROJECT}/listening_test/KEY_DO_NOT_SHARE.csv      (from build_listening_clips.py; keep private)
  {PROJECT}/results/listening_test/clip_ratings.csv  (from analyze_listening_test.py)
  {PROJECT}/data/processed/melody_segments.npz       (training split, for the nearest-neighbour distance)
  evaluate.py in the same folder as this script
Writes {PROJECT}/results/listening_test/rq2_clip_scores.csv and rq2_clip_correlations.csv

Usage in Colab:  !python rq2_clip_correlation.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = "/content/drive/MyDrive/melody_thesis"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import nearest_hamming, notes_of  # noqa: E402

MAJOR = np.array([0, 2, 4, 5, 7, 9, 11])
MINOR = np.array([0, 2, 3, 5, 7, 8, 10])          # natural minor
SCALES = [set((s + t) % 12) for t in range(12) for s in (MAJOR, MINOR)]


def entropy_bits(values):
    _, c = np.unique(values, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def scores(tokens):
    nt = notes_of(tokens)
    pitch = np.array([n[1] for n in nt])
    dur = np.array([n[2] for n in nt])
    pc = pitch % 12
    return {"pitch_range": float(pitch.max() - pitch.min()),
            "pc_entropy": entropy_bits(pc),
            "in_key": max(np.isin(pc, list(s)).mean() for s in SCALES),
            "length_variety": entropy_bits(dur)}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    key = pd.read_csv(os.path.join(PROJECT, "listening_test", "KEY_DO_NOT_SHARE.csv"))
    key["clip"] = key["code"].str[1:].astype(int)
    toks = np.stack([np.array(t.split(), dtype=np.int64) for t in key["tokens"]])
    S = pd.DataFrame([scores(t) for t in toks])
    train = np.load(os.path.join(PROJECT, "data/processed/melody_segments.npz"))["train"]
    S["nn_distance"] = nearest_hamming(toks, train)
    S["clip"], S["source"] = key["clip"].values, key["source"].values

    r = pd.read_csv(os.path.join(PROJECT, "results", "listening_test", "clip_ratings.csv"))
    m = S.merge(r.drop(columns="source"), on="clip")
    assert len(m) == 60, f"expected 60 clips, got {len(m)}"
    out_dir = os.path.join(PROJECT, "results", "listening_test")
    m.to_csv(os.path.join(out_dir, "rq2_clip_scores.csv"), index=False)

    predictors = ["pitch_range", "pc_entropy", "in_key", "length_variety", "nn_distance"]
    rows = []
    for y in ["overall", "pleasing", "coherent", "rhythm", "fresh"]:
        res = [stats.spearmanr(m[x], m[y]) for x in predictors]
        ph = holm([q.pvalue for q in res])
        rows += [{"rating": y, "score": x, "rho": q.statistic, "p": q.pvalue, "p_holm": h}
                 for x, q, h in zip(predictors, res, ph)]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "rq2_clip_correlations.csv"), index=False)

    pd.set_option("display.width", 160)
    print("Spearman correlations, per-clip score vs mean listener rating (60 clips; Holm within each rating)")
    print(out.pivot(index="score", columns="rating", values="rho").round(2).to_string())
    print("\nHolm-corrected p:")
    print(out.pivot(index="score", columns="rating", values="p_holm").round(3).to_string())
    print("\nMean score by source:")
    print(m.groupby("source")[predictors + ["overall"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
