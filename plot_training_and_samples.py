"""
Training curves, pitch histograms and example melodies (thesis Chapter 4, Sections 4.2-4.3)
Project: Generating Novel Melodic Content using Deep Learning technologies

Reads checkpoints/{vae,gan,vqgan}/seed*/history.csv and generated.npz and writes, to results/figures/:
  fig4_1_vae_losses.png       VAE validation reconstruction loss and KL per update (3 seeds)
  fig4_2_gan_training.png     GAN Wasserstein estimate, pitch-class overlap and unique share (3 seeds)
  fig4_3_vqgan_losses.png     VQ-GAN reconstruction, codebook usage and prior NLL (3 seeds)
  fig4_4_pitch_histograms.png pitch histograms of real validation melodies vs each model
  final_training_metrics.csv  last/best value of each training measure, per model and seed
  example_melodies.txt        first 3 generated melodies per model (seed 1) as note lists

Usage in Colab (CPU is enough):
    PROJECT = '/content/drive/MyDrive/melody_thesis'
    !python {PROJECT}/plot_training_and_samples.py
"""

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = "/content/drive/MyDrive/melody_thesis"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import melody_lib as ml   # noqa: E402

CK = f"{PROJECT}/checkpoints"
OUT = f"{PROJECT}/results/figures"
os.makedirs(OUT, exist_ok=True)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def histories(model):
    out = {}
    for p in sorted(glob.glob(f"{CK}/{model}/seed*/history.csv")):
        seed = os.path.basename(os.path.dirname(p))
        out[seed] = pd.read_csv(p)
    return out


def num(s):
    return pd.to_numeric(s, errors="coerce")


rows = []

# ---------------------------------------------------------------- VAE
vae = histories("vae")
if vae:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for seed, h in vae.items():
        ax[0].plot(h.step, num(h.val_recon_per_token), label=seed)
        ax[1].plot(h.step, num(h.val_kl), label=seed)
        rows.append({"model": "vae", "seed": seed, "updates": int(h.step.max()),
                     "best_val_recon_per_token": num(h.val_recon_per_token).min(),
                     "final_val_token_acc": num(h.val_token_acc).iloc[-1],
                     "final_val_kl_nats": num(h.val_kl).iloc[-1]})
    ax[0].set(title="VAE validation reconstruction loss", xlabel="update", ylabel="cross-entropy per token (nats)")
    ax[1].set(title="VAE validation KL divergence", xlabel="update", ylabel="KL (nats per melody)")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_1_vae_losses.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- GAN
gan = histories("gan")
if gan:
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for seed, h in gan.items():
        ax[0].plot(h.gen_update, num(h.wasserstein_est), label=seed)
        ax[1].plot(h.gen_update, num(h.pch_overlap), label=seed)
        ax[2].plot(h.gen_update, num(h.unique_frac), label=seed)
        best = num(h.pch_overlap)[num(h.unique_frac) >= 0.95]
        rows.append({"model": "gan", "seed": seed, "updates": int(num(h.total_updates).max()),
                     "final_wasserstein_est": num(h.wasserstein_est).iloc[-1],
                     "final_critic_loss": num(h.critic_loss).iloc[-1],
                     "best_pch_overlap_selected": best.max() if len(best) else np.nan,
                     "final_unique_frac": num(h.unique_frac).iloc[-1],
                     "final_notes_per_melody": num(h.notes_per_melody).iloc[-1]})
    ax[0].set(title="GAN critic's Wasserstein estimate", xlabel="generator update", ylabel="estimate")
    ax[1].set(title="Pitch-class histogram overlap", xlabel="generator update", ylabel="overlap with real")
    ax[2].set(title="Share of unique melodies", xlabel="generator update", ylabel="unique fraction")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_2_gan_training.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- VQ-GAN
vq = histories("vqgan")
if vq:
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for seed, h in vq.items():
        s1, s2 = h[h.stage == 1], h[h.stage == 2]
        ax[0].plot(s1["update"], num(s1.val_recon_per_token), label=seed)
        ax[1].plot(s1["update"], num(s1.codebook_usage), label=seed)
        ax[2].plot(s2["update"], num(s2.val_code_nll), label=seed)
        rows.append({"model": "vqgan", "seed": seed, "updates": int(s1["update"].max() + s2["update"].max()),
                     "best_val_recon_per_token": num(s1.val_recon_per_token).min(),
                     "final_val_token_acc": num(s1.val_token_acc).iloc[-1],
                     "final_vq_loss": num(s1.vq_loss).iloc[-1],
                     "final_codebook_usage": num(s1.codebook_usage).iloc[-1],
                     "best_val_code_nll": num(s2.val_code_nll).min()})
    ax[0].set(title="VQ-GAN validation reconstruction loss", xlabel="autoencoder update",
              ylabel="cross-entropy per token (nats)")
    ax[1].set(title="Codebook usage", xlabel="autoencoder update", ylabel="share of 512 codes used")
    ax[2].set(title="Prior validation NLL", xlabel="prior update", ylabel="nats per code")
    ax[2].axhline(np.log(512), ls="--", c="grey", lw=1); ax[2].text(0, np.log(512), " uniform guess", va="bottom")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_3_vqgan_losses.png", dpi=200); plt.close(fig)

pd.DataFrame(rows).round(4).to_csv(f"{OUT}/final_training_metrics.csv", index=False)

# ---------------------------------------------------------------- pitch histograms
data = np.load(f"{PROJECT}/data/processed/melody_segments.npz")
sets = {"real (validation)": data["val"]}
for m in ["vae", "gan", "vqgan"]:
    files = sorted(glob.glob(f"{CK}/{m}/seed*/generated.npz"))
    if files:
        sets[m.upper().replace("VQGAN", "VQ-GAN")] = np.concatenate([np.load(f)["samples"] for f in files])

pitches = np.arange(ml.PITCH_MIN, ml.PITCH_MAX + 1)
fig, ax = plt.subplots(figsize=(11, 3.8))
w = 0.8 / len(sets)
for i, (name, arr) in enumerate(sets.items()):
    notes = arr[arr >= ml.NOTE_ON_OFFSET].astype(int) - ml.NOTE_ON_OFFSET
    counts = np.array([(notes == p).sum() for p in pitches], float)
    ax.bar(pitches + (i - (len(sets) - 1) / 2) * w, counts / counts.sum(), width=w, label=name)
ax.set_xticks(pitches[::2]); ax.set_xticklabels([f"{NOTE_NAMES[p % 12]}{p // 12 - 1}" for p in pitches[::2]], rotation=90)
ax.set(title="Pitch distribution of note onsets", xlabel="pitch", ylabel="share of notes")
ax.legend(); ax.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_4_pitch_histograms.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- example melodies
with open(f"{OUT}/example_melodies.txt", "w") as f:
    for m in ["vae", "gan", "vqgan"]:
        p = f"{CK}/{m}/seed1/generated.npz"
        if not os.path.exists(p):
            continue
        s = np.load(p)["samples"]
        for i in range(3):
            notes = [f"{NOTE_NAMES[(t - 2) % 12]}{(t - 2) // 12 - 1}@{k}" for k, t in enumerate(s[i]) if t >= 2]
            f.write(f"{m} seed1 #{i}: {' '.join(notes)}\n")

df = pd.DataFrame(rows).round(4)
for m, g in df.groupby("model", sort=False):
    print(g.dropna(axis=1, how="all").to_string(index=False), "\n")
print(f"\nSaved figures and tables to {OUT}")
