"""
Phase 2, Model 1: VAE baseline (Chapter 3, Section 3.3; Objective O2)
Project: Generating Novel Melodic Content using Deep Learning technologies

MusicVAE-style 2-bar melody VAE (Roberts et al., 2018):
  encoder : 2-layer bidirectional LSTM -> mean and log-variance of z (128-d)
  decoder : 2-layer autoregressive LSTM conditioned on z (flat, as MusicVAE 2-bar)
  loss    : cross-entropy reconstruction + beta * max(KL - free_bits, 0)
            beta annealed 0 -> 0.2 over the first 10k updates, free bits = 48
  training: Adam, lr 1e-3 decaying to 1e-5, batch 512, 50,000 updates,
            +/-5 semitone transposition on training batches only
  selection: checkpoint with the lowest validation reconstruction loss (best.pt)

Resumable: a checkpoint (last.pt) is written every --ckpt-every updates. If
Colab disconnects, rerun the SAME command and training continues from there.

Usage in Colab (GPU runtime):
    PROJECT = '/content/drive/MyDrive/melody_thesis'
    !python {PROJECT}/train_vae.py --seed 1
    !python {PROJECT}/train_vae.py --seed 2
    !python {PROJECT}/train_vae.py --seed 3
Quick test (a few minutes):
    !python {PROJECT}/train_vae.py --seed 0 --steps 300 --val-every 100 --ckpt-every 100 --out-root /content/vae_test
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


class MelodyVAE(nn.Module):
    def __init__(self, latent=128, hidden=512, layers=2):
        super().__init__()
        self.latent = latent
        self.encoder = ml.BiLSTMEncoder(hidden, layers)
        self.to_mu = nn.Linear(self.encoder.out_dim, latent)
        self.to_logvar = nn.Linear(self.encoder.out_dim, latent)
        self.decoder = ml.LSTMDecoder(latent, hidden, layers, autoregressive=True)

    def encode(self, tokens):
        _, summary = self.encoder(F.one_hot(tokens, ml.N_TOKENS).float())
        return self.to_mu(summary), self.to_logvar(summary).clamp(-10, 10)

    def forward(self, tokens, sample_z=True):
        mu, logvar = self.encode(tokens)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample_z else mu
        logits = self.decoder(z, targets=tokens)
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(dim=1)   # per example, nats
        return logits, kl

    @torch.no_grad()
    def generate(self, n, device, temperature=1.0):
        z = torch.randn(n, self.latent, device=device)
        return self.decoder.sample(z, temperature)


def recon_loss(logits, tokens):
    """Summed over the 32 steps, averaged over the batch (and per-token mean)."""
    ce = F.cross_entropy(logits.reshape(-1, ml.N_TOKENS).float(), tokens.reshape(-1),
                         reduction="none").view(tokens.shape)
    return ce.sum(dim=1).mean(), ce.mean()


@torch.no_grad()
def evaluate(model, data, batch_size, use_amp):
    model.eval()
    tot = {"recon_tok": 0.0, "acc": 0.0, "kl": 0.0, "n": 0}
    for i in range(0, data.shape[0], batch_size):
        x = data[i:i + batch_size]
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
            logits, kl = model(x, sample_z=False)        # z = mean: deterministic score
        _, ce_tok = recon_loss(logits, x)
        acc = (logits.argmax(-1) == x).float().mean()
        b = x.shape[0]
        tot["recon_tok"] += ce_tok.item() * b
        tot["acc"] += acc.item() * b
        tot["kl"] += kl.float().mean().item() * b
        tot["n"] += b
    model.train()
    n = tot.pop("n")
    return {k: v / n for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{PROJECT}/data/processed/melody_segments.npz")
    ap.add_argument("--out-root", default=f"{PROJECT}/checkpoints/vae")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--latent", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-decay", type=float, default=0.9999)
    ap.add_argument("--beta-max", type=float, default=0.2)
    ap.add_argument("--anneal-steps", type=int, default=10_000)
    ap.add_argument("--free-bits", type=float, default=48.0)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--val-size", type=int, default=20_000,
                    help="validation segments used for the periodic check")
    ap.add_argument("--n-generate", type=int, default=1000)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    args = ap.parse_args()

    out = os.path.join(args.out_root, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    ml.set_seed(args.seed)
    device = ml.get_device()
    use_amp = device.type == "cuda" and not args.no_amp

    data = ml.load_segments(args.data, device)
    g = torch.Generator(device=device)
    g.manual_seed(args.seed)
    val_sub = data["val"][torch.randperm(data["val"].shape[0], generator=g, device=device)[:args.val_size]]

    model = MelodyVAE(args.latent, args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    n_params = ml.count_parameters(model)
    print(f"VAE trainable parameters: {n_params:,}")
    ml.write_json(os.path.join(out, "config.json"), {**vars(args), "params": n_params})

    step, best = 0, math.inf
    last_path, best_path = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")
    hist_path = os.path.join(out, "history.csv")
    if os.path.exists(last_path):
        ck = ml.load_checkpoint(last_path, device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"]); g.set_state(ck["gen"].to(g.get_state().device))
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        step, best = ck["step"], ck["best"]
        print(f"Resumed from step {step:,} (best val recon {best:.4f})")

    stream = ml.batches(data["train"], args.batch, generator=g)
    model.train()
    t0, run = time.time(), {"loss": 0.0, "recon_tok": 0.0, "kl": 0.0, "n": 0}
    while step < args.steps:
        x = ml.augment_transpose(next(stream))
        lr = max(args.lr_min, args.lr * args.lr_decay ** step)
        for pg in opt.param_groups:
            pg["lr"] = lr
        beta = args.beta_max * min(1.0, step / max(1, args.anneal_steps))

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, kl = model(x)
        recon, ce_tok = recon_loss(logits, x)
        kl_mean = kl.float().mean()
        loss = recon + beta * torch.clamp(kl_mean - args.free_bits, min=0)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        run["loss"] += loss.item(); run["recon_tok"] += ce_tok.item(); run["kl"] += kl_mean.item(); run["n"] += 1

        if step % args.val_every == 0 or step == args.steps:
            v = evaluate(model, val_sub, 2048, use_amp)
            n = max(1, run.pop("n"))
            row = {"step": step, "lr": f"{lr:.2e}", "beta": round(beta, 4),
                   "train_loss": round(run["loss"] / n, 4),
                   "train_recon_per_token": round(run["recon_tok"] / n, 4),
                   "train_kl": round(run["kl"] / n, 3),
                   "val_recon_per_token": round(v["recon_tok"], 4),
                   "val_token_acc": round(v["acc"], 4), "val_kl": round(v["kl"], 3),
                   "sec_per_step": round((time.time() - t0) / args.val_every, 4)}
            ml.append_history(hist_path, row)
            print(row)
            if v["recon_tok"] < best:
                best = v["recon_tok"]
                ml.save_checkpoint(best_path, model=model.state_dict(), step=step,
                                   val_recon_per_token=best, config=vars(args))
            run, t0 = {"loss": 0.0, "recon_tok": 0.0, "kl": 0.0, "n": 0}, time.time()

        if step % args.ckpt_every == 0 or step == args.steps:
            ml.save_checkpoint(last_path, model=model.state_dict(), opt=opt.state_dict(),
                               scaler=scaler.state_dict(), gen=g.get_state(),
                               cpu_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                               step=step, best=best)

    # ---- after training: generate melodies from the best checkpoint
    samples_path = os.path.join(out, "generated.npz")
    if args.n_generate and not os.path.exists(samples_path):
        model.load_state_dict(ml.load_checkpoint(best_path, device)["model"])
        model.eval()
        torch.manual_seed(1000 + args.seed)
        gen = torch.cat([model.generate(min(500, args.n_generate - i), device)
                         for i in range(0, args.n_generate, 500)]).cpu().numpy().astype(np.uint8)
        np.savez_compressed(samples_path, samples=gen)
        midi_dir = os.path.join(out, "generated_midi")
        os.makedirs(midi_dir, exist_ok=True)
        for i in range(min(20, len(gen))):
            ml.tokens_to_midi(gen[i], os.path.join(midi_dir, f"vae_seed{args.seed}_{i:02d}.mid"))
        print(f"Saved {len(gen)} generated melodies to {samples_path} (20 as MIDI in {midi_dir})")
    print(f"Done. Best validation reconstruction loss per token: {best:.4f}")


if __name__ == "__main__":
    main()
