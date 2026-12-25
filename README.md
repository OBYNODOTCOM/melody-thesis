# Generating Novel Melodic Content using Deep Learning Technologies

Code and results for an MSc Data Science thesis at the University of Sunderland (Obinna Onu, 2026).

The project compares three generative architectures for **2-bar monophonic melodies** under one shared protocol:

- a **VAE** baseline (MusicVAE-style, BiLSTM encoder, LSTM decoder)
- a **GAN** (WGAN-GP, LSTM generator, convolutional critic)
- a **VQ-GAN** (vector-quantised autoencoder with an adversarial loss and a Transformer prior)

All three are trained on the same Lakh MIDI melody data, with the same 130-token representation, a budget of 50,000 updates, model sizes within ±10% and three random seeds each. They are evaluated with objective metrics and a blind online listening test.

**Interactive results table (Appendix H):** https://obynodotcom.github.io/melody-thesis/

## Main results

| Model | Overlapping area ↑ | KLD ↓ | Pitch MSE ×1000 ↓ | Listener rating (1–5) |
| --- | --- | --- | --- | --- |
| Real melodies (ceiling) | 0.987 | 0.0012 | 0.026 | 3.75 (human clips) |
| VQ-GAN | 0.958 | 0.0095 | 0.713 | 3.74 |
| GAN | 0.930 | 0.0243 | 0.456 | 3.43 |
| VAE | 0.921 | 0.0269 | 0.602 | 3.66 |

- The VQ-GAN came closest to real melodies on the objective metrics, but listeners rated it level with the VAE and with human melodies.
- Listeners rated the GAN lowest; only the VAE's advantage over the GAN in rhythmic consistency survived Bonferroni correction (21 participants in the main analysis).
- For single melodies, the proportion of notes in one key predicted listener ratings best (Spearman ρ = 0.45); distance from the training data predicted nothing.

## Repository contents

| File | Purpose |
| --- | --- |
| `preprocess_lmd_melodies.py` | Extracts, cleans, encodes, deduplicates and splits 2-bar melodies from Lakh MIDI (LMD-full) |
| `melody_lib.py` | Shared helpers: data loading, transposition augmentation, checkpoints, MIDI export |
| `train_vae.py` | Trains the VAE baseline and generates 1,000 melodies |
| `train_gan.py` | Trains the WGAN-GP and generates 1,000 melodies |
| `train_vqgan.py` | Trains the VQ-GAN autoencoder, critic and Transformer prior, and generates 1,000 melodies |
| `evaluate.py` | Objective evaluation: Yang and Lerch features, KLD, overlapping area, pitch MSE, novelty, diversity, statistical tests |
| `plot_training_and_samples.py` | Figures 4.1–4.4 (training curves, pitch histograms) |
| `plot_example_melodies.py` | Figure 4.5 (example piano rolls) |
| `build_listening_clips.py` | Selects, screens and renders the 60 listening-test clips (FluidSynth piano, MP3) |
| `analyze_listening_test.py` | Listening-test analysis: Friedman, Wilcoxon, mixed model, Krippendorff's alpha, Figure 4.6 |
| `rq2_clip_correlation.py` | Clip-level correlations between per-melody scores and listener ratings (RQ2) |
| `docs/index.html` | Interactive per-seed metrics table (Appendix H), served by GitHub Pages |
| `results/` | Metric tables, figures, example melodies and anonymised listening-test ratings |

## How to reproduce

The scripts were run on Google Colab and Kaggle (NVIDIA T4 GPU). Each script has a `PROJECT` path at the top, set to `/content/drive/MyDrive/melody_thesis`; change it if your folder is elsewhere.

**Requirements:** Python 3.10+, PyTorch (CUDA), NumPy, pandas, SciPy, matplotlib, pretty_midi. The listening-test analysis also needs statsmodels and krippendorff. Rendering the clips needs FluidSynth, a General MIDI soundfont and ffmpeg.

```bash
pip install torch numpy pandas scipy matplotlib pretty_midi statsmodels krippendorff
```

**1. Preprocess the data.** Download `lmd_full.tar.gz` from the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) and unpack it.

```bash
python preprocess_lmd_melodies.py --lmd /content/lmd_full --out /content/drive/MyDrive/melody_thesis/data/processed
```

**2. Train each model with three seeds** (several hours per seed on a T4; runs resume from the last checkpoint).

```bash
python train_vae.py --seed 1      # repeat with --seed 2 and --seed 3
python train_gan.py --seed 1
python train_vqgan.py --seed 1
```

**3. Evaluate and plot.**

```bash
python evaluate.py --recon
python plot_training_and_samples.py
python plot_example_melodies.py
```

**4. Listening test.**

```bash
python build_listening_clips.py
python analyze_listening_test.py data_melodystudy_YYYY-MM-DD.csv --out results/listening_test
python rq2_clip_correlation.py
```

`analyze_listening_test.py` reads the CSV exported from SoSci Survey (UTF-16, tab-separated, with variable labels).

## Data and privacy

- The Lakh MIDI Dataset is not redistributed here; download it from its original source.
- The listening-test ratings in `results/listening_test/` are anonymous: no names, emails or IP addresses were collected.
- The file that maps clip codes to their sources (`KEY_DO_NOT_SHARE.csv`) is deliberately not included, so the clips stay blind for any future listeners.

## Citation

Onu, O. (2026) *melody-thesis: Generating novel melodic content using deep learning technologies* [Source code]. GitHub. Available at: https://github.com/OBYNODOTCOM/melody-thesis
