"""
Phase 2, Model 3: VQ-GAN (Chapter 3, Section 3.3; Objective O3)
Project: Generating Novel Melodic Content using Deep Learning technologies

Two-stage design of Esser, Rombach and Ommer (2021), adapted to 2-bar melodies
and built from the same blocks as the VAE and GAN (melody_lib):

STAGE 1 - vector-quantised autoencoder with an adversarial loss
  encoder   : 2-layer bidirectional LSTM; its output at the end of each beat
              (every 4 steps) -> 8 latent vectors of 128 dimensions
  quantiser : each vector replaced by its nearest entry in a learned codebook
              of 512 codes (van den Oord, Vinyals and Kavukcuoglu, 2017),
              looked up in a 16-d l2-normalised space and projected back to
              128-d (factorised codes of Improved VQGAN, Yu et al., 2022);
              codebook + commitment loss (beta = 0.25); unused codes are
              re-initialised from encoder outputs ("random restarts", as in
              Jukebox - Dhariwal et al., 2020)
  decoder   : 2-layer LSTM, conditioned at every step on the code of its beat;
              non-autoregressive, like the convolutional decoder of VQGAN
              (the Stage 2 prior handles the autoregression over codes)
  warm-up   : the first 1,000 updates train the autoencoder WITHOUT quantisation;
              the codebook is then initialised from real encoder outputs.
              (Without this, codes collapsed to ~2% use in testing.)
  critic    : 2-layer bidirectional LSTM (same block as the GAN critic);
              decoder output passed as straight-through Gumbel-softmax tokens
  loss      : cross-entropy reconstruction + VQ losses
              + adaptive weight x hinge adversarial loss (Esser et al., 2021),
              adversarial part switched on after --disc-start updates
  (No perceptual loss: there is no pre-trained perceptual network for melody.)

STAGE 2 - prior over codes
  a small causal Transformer learns p(code_1..code_8); new melodies are made by
  sampling 8 codes and decoding them.

Size: hidden size 352 (instead of 512) and a 3-layer Transformer prior keep the
total within +/-10% of the VAE (13.38M vs 13.21M trainable parameters).

Budget: 50,000 optimiser updates in total, shared between the stages:
  20,000 autoencoder + 15,000 critic (from update 5,000) + 15,000 prior.

Selection: Stage 1 -> lowest validation reconstruction loss; Stage 2 -> lowest
validation code negative log-likelihood. Resumable: rerun the SAME command.

Usage (GPU):
    !python {PROJECT}/train_vqgan.py --seed 1
Quick test:
    !python {PROJECT}/train_vqgan.py --seed 0 --ae-updates 200 --vq-warmup 50 --disc-start 100 --prior-updates 100 --val-every 50 --ckpt-every 50 --out-root /content/vqgan_test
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
N_CODES_PER_SEG = ml.SEQ_LEN // ml.STEPS_PER_BEAT        # 8 (one per beat)


# ------------------------------------------------------------------ stage 1
class VectorQuantiser(nn.Module):
    """Nearest-code quantiser. With lookup_dim > 0 it uses the factorised,
    l2-normalised codes of Improved VQGAN (Yu et al., 2022): each latent vector is
    projected to a small lookup space (default 16-d), normalised, matched to the
    nearest normalised code by cosine similarity, and projected back up."""

    def __init__(self, n_codes=512, dim=128, beta=0.25, lookup_dim=16):
        super().__init__()
        self.factorised = bool(lookup_dim)
        ld = lookup_dim if self.factorised else dim
        self.codebook = nn.Embedding(n_codes, ld)
        self.codebook.weight.data.uniform_(-1 / n_codes, 1 / n_codes)
        if self.factorised:
            self.down, self.up = nn.Linear(dim, ld), nn.Linear(ld, dim)
        self.beta = beta
        self.register_buffer("usage", torch.zeros(n_codes))

    def to_lookup(self, z):
        return F.normalize(self.down(z), dim=-1) if self.factorised else z

    def codes(self):
        w = self.codebook.weight
        return F.normalize(w, dim=-1) if self.factorised else w

    def embed(self, idx):
        """Code indices -> latent vectors the decoder reads."""
        q = self.codes()[idx]
        return self.up(q) if self.factorised else q

    def forward(self, z):                                   # z: (B, 8, dim)
        zl = self.to_lookup(z)
        flat = zl.reshape(-1, zl.shape[-1])
        cb = self.codes()
        if self.factorised:
            idx = (flat @ cb.t()).argmax(1)                 # cosine similarity
        else:
            dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ cb.t() + cb.pow(2).sum(1)[None]
            idx = dist.argmin(1)
        ql = cb[idx].view_as(zl)
        vq_loss = F.mse_loss(ql, zl.detach()) + self.beta * F.mse_loss(zl, ql.detach())
        ql = zl + (ql - zl).detach()                        # straight-through estimator
        q = self.up(ql) if self.factorised else ql
        if self.training:
            counts = torch.bincount(idx, minlength=self.usage.numel()).float()
            self.usage.mul_(0.99).add_(counts, alpha=0.01)
        return q, idx.view(z.shape[0], -1), vq_loss

    @torch.no_grad()
    def init_from(self, z):
        """Data-dependent start: codebook = random encoder outputs (avoids early code collapse)."""
        flat = self.to_lookup(z).reshape(-1, self.codebook.embedding_dim)
        pick = flat[torch.randint(0, flat.shape[0], (self.codebook.num_embeddings,), device=z.device)]
        self.codebook.weight.data.copy_(pick + 0.01 * torch.randn_like(pick))
        self.usage.fill_(1.0)

    @torch.no_grad()
    def restart_dead_codes(self, z, threshold=0.01):
        """Re-initialise rarely used codes from random encoder outputs (Dhariwal et al., 2020)."""
        dead = (self.usage < threshold).nonzero().squeeze(1)
        if dead.numel():
            flat = self.to_lookup(z).reshape(-1, self.codebook.embedding_dim)
            pick = flat[torch.randint(0, flat.shape[0], (dead.numel(),), device=z.device)]
            self.codebook.weight.data[dead] = pick
            self.usage[dead] = 1.0
        return int(dead.numel())


class VQAutoencoder(nn.Module):
    def __init__(self, hidden=352, code_dim=128, n_codes=512, lookup_dim=16):
        super().__init__()
        self.encoder = ml.BiLSTMEncoder(hidden)
        self.to_code = nn.Linear(self.encoder.out_dim, code_dim)
        self.norm = nn.LayerNorm(code_dim)     # keeps latent vectors on a common scale
        self.vq = VectorQuantiser(n_codes, code_dim, lookup_dim=lookup_dim)
        self.decoder = ml.LSTMDecoder(code_dim, hidden, autoregressive=False)

    def encode(self, tokens):
        seq, _ = self.encoder(F.one_hot(tokens, ml.N_TOKENS).float())
        beat_ends = seq[:, ml.STEPS_PER_BEAT - 1::ml.STEPS_PER_BEAT]   # (B, 8, 2H)
        return self.norm(self.to_code(beat_ends))

    def decode_codes(self, q):                              # q: (B, 8, dim)
        c = q.repeat_interleave(ml.STEPS_PER_BEAT, dim=1)   # (B, 32, dim)
        return self.decoder(c)                              # logits (B, 32, 130)

    def forward(self, tokens, quantise=True):
        z = self.encode(tokens)
        if not quantise:                                    # warm-up: continuous autoencoder
            return self.decode_codes(z), None, torch.zeros((), device=z.device), z
        q, idx, vq_loss = self.vq(z)
        return self.decode_codes(q), idx, vq_loss, z

    @torch.no_grad()
    def decode_indices(self, idx):
        return self.decode_codes(self.vq.embed(idx)).argmax(-1)


class Critic(nn.Module):
    def __init__(self, hidden=352):
        super().__init__()
        self.body = ml.BiLSTMEncoder(hidden)
        self.head = nn.Linear(self.body.out_dim, 1)

    def forward(self, x_onehot):
        _, s = self.body(x_onehot)
        return self.head(s).squeeze(-1)


# ------------------------------------------------------------------ stage 2
class CodePrior(nn.Module):
    """Causal Transformer over the 8 codes of a segment (index n_codes = start token)."""

    def __init__(self, n_codes=512, d=256, layers=3, heads=4, ff=1024):
        super().__init__()
        self.n_codes = n_codes
        self.tok = nn.Embedding(n_codes + 1, d)
        self.pos = nn.Embedding(N_CODES_PER_SEG + 1, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1, batch_first=True)
        self.net = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, n_codes)
        self.register_buffer("mask", torch.triu(torch.full((N_CODES_PER_SEG, N_CODES_PER_SEG),
                                                           float("-inf")), diagonal=1))

    def forward(self, idx):                                  # idx (B, 8) -> logits (B, 8, n_codes)
        start = torch.full((idx.shape[0], 1), self.n_codes, device=idx.device, dtype=idx.dtype)
        x = torch.cat([start, idx[:, :-1]], 1)
        h = self.tok(x) + self.pos(torch.arange(N_CODES_PER_SEG, device=idx.device))
        return self.head(self.net(h, mask=self.mask))

    @torch.no_grad()
    def sample(self, n, device, temperature=1.0):
        idx = torch.zeros(n, 0, dtype=torch.long, device=device)
        for t in range(N_CODES_PER_SEG):
            padded = torch.cat([idx, torch.zeros(n, N_CODES_PER_SEG - t, dtype=torch.long, device=device)], 1)
            logits = self(padded)[:, t] / temperature
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], 1)
        return idx


# ------------------------------------------------------------------ helpers
def adaptive_weight(rec_loss, g_loss, last_layer, disc_weight):
    """lambda = ||grad rec|| / (||grad adv|| + 1e-4), at the decoder's last layer (Esser et al., 2021)."""
    g_rec = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_adv = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    w = g_rec.norm() / (g_adv.norm() + 1e-4)
    return torch.clamp(w, 0.0, 1e4).detach() * disc_weight


@torch.no_grad()
def eval_ae(ae, data, bs=2048):
    ae.eval()
    tot_ce, tot_acc, used, n = 0.0, 0.0, set(), 0
    for i in range(0, data.shape[0], bs):
        x = data[i:i + bs]
        logits, idx, _, _ = ae(x)
        tot_ce += F.cross_entropy(logits.reshape(-1, ml.N_TOKENS), x.reshape(-1)).item() * x.shape[0]
        tot_acc += (logits.argmax(-1) == x).float().mean().item() * x.shape[0]
        used.update(idx.unique().tolist())
        n += x.shape[0]
    ae.train()
    return tot_ce / n, tot_acc / n, len(used) / ae.vq.codebook.num_embeddings


@torch.no_grad()
def encode_indices(ae, x):
    ae.eval()
    _, idx, _, _ = ae(x)
    return idx


@torch.no_grad()
def eval_prior(prior, ae, data, bs=2048):
    prior.eval()
    tot, n = 0.0, 0
    for i in range(0, data.shape[0], bs):
        idx = encode_indices(ae, data[i:i + bs])
        logits = prior(idx)
        tot += F.cross_entropy(logits.reshape(-1, prior.n_codes), idx.reshape(-1)).item() * idx.shape[0]
        n += idx.shape[0]
    prior.train()
    return tot / n


def rng_state(g, device):
    return {"gen": g.get_state(), "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None}


def set_rng_state(s, g, device):
    g.set_state(s["gen"].to(g.get_state().device))
    torch.set_rng_state(s["cpu"].cpu().to(torch.uint8))   # checkpoint was loaded onto the GPU
    if device.type == "cuda" and s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"].cpu().to(torch.uint8))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{PROJECT}/data/processed/melody_segments.npz")
    ap.add_argument("--out-root", default=f"{PROJECT}/checkpoints/vqgan")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ae-updates", type=int, default=20_000)
    ap.add_argument("--disc-start", type=int, default=5_000)
    ap.add_argument("--vq-warmup", type=int, default=1_000,
                    help="first updates train a continuous autoencoder before quantisation")
    ap.add_argument("--prior-updates", type=int, default=15_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=352)
    ap.add_argument("--code-dim", type=int, default=128)
    ap.add_argument("--n-codes", type=int, default=512)
    ap.add_argument("--lookup-dim", type=int, default=16,
                    help="factorised l2-normalised code lookup (Yu et al., 2022); 0 = plain 128-d codes")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-disc", type=float, default=1e-4)
    ap.add_argument("--lr-prior", type=float, default=3e-4)
    ap.add_argument("--disc-weight", type=float, default=0.8)
    ap.add_argument("--restart-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--val-size", type=int, default=20_000)
    ap.add_argument("--n-generate", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop cleanly after this many minutes, saving progress (0 = no limit); "
                         "rerun the same command later to resume")
    args = ap.parse_args()
    t_start = time.time()

    def out_of_time():
        return args.max_minutes and (time.time() - t_start) > args.max_minutes * 60

    out = os.path.join(args.out_root, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    ml.set_seed(args.seed)
    device = ml.get_device()
    data = ml.load_segments(args.data, device)
    g = torch.Generator(device=device)
    g.manual_seed(args.seed)
    val_sub = data["val"][torch.randperm(data["val"].shape[0], generator=g, device=device)[:args.val_size]]

    ae = VQAutoencoder(args.hidden, args.code_dim, args.n_codes, args.lookup_dim).to(device)
    critic = Critic(args.hidden).to(device)
    prior = CodePrior(args.n_codes).to(device)
    opt_ae = torch.optim.Adam(ae.parameters(), lr=args.lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr_disc, betas=(0.5, 0.9))
    opt_p = torch.optim.AdamW(prior.parameters(), lr=args.lr_prior, weight_decay=0.01)
    sizes = {"autoencoder": ml.count_parameters(ae), "critic": ml.count_parameters(critic),
             "prior": ml.count_parameters(prior)}
    sizes["total"] = sum(sizes.values())
    budget = args.ae_updates + max(0, args.ae_updates - args.disc_start) + args.prior_updates
    print("VQ-GAN trainable parameters:", {k: f"{v:,}" for k, v in sizes.items()})
    print(f"Budget: {args.ae_updates:,} autoencoder + {max(0, args.ae_updates - args.disc_start):,} critic "
          f"+ {args.prior_updates:,} prior = {budget:,} updates")
    ml.write_json(os.path.join(out, "config.json"), {**vars(args), "params": sizes, "total_updates": budget})

    last_path = os.path.join(out, "last.pt")
    best_ae_path, best_prior_path = os.path.join(out, "best_ae.pt"), os.path.join(out, "best_prior.pt")
    hist_path = os.path.join(out, "history.csv")
    ae_step, p_step, best_ae, best_prior = 0, 0, math.inf, math.inf
    if os.path.exists(last_path):
        ck = ml.load_checkpoint(last_path, device)
        ae.load_state_dict(ck["ae"]); critic.load_state_dict(ck["critic"]); prior.load_state_dict(ck["prior"])
        opt_ae.load_state_dict(ck["opt_ae"]); opt_c.load_state_dict(ck["opt_c"]); opt_p.load_state_dict(ck["opt_p"])
        set_rng_state(ck["rng"], g, device)
        ae_step, p_step, best_ae, best_prior = ck["ae_step"], ck["p_step"], ck["best_ae"], ck["best_prior"]
        print(f"Resumed: autoencoder update {ae_step:,}, prior update {p_step:,}")

    def save_last():
        ml.save_checkpoint(last_path, ae=ae.state_dict(), critic=critic.state_dict(), prior=prior.state_dict(),
                           opt_ae=opt_ae.state_dict(), opt_c=opt_c.state_dict(), opt_p=opt_p.state_dict(),
                           rng=rng_state(g, device), ae_step=ae_step, p_step=p_step,
                           best_ae=best_ae, best_prior=best_prior)

    stream = ml.batches(data["train"], args.batch, generator=g)

    # ======================= STAGE 1: VQ autoencoder + critic
    t0 = time.time()
    run = {"rec": 0.0, "vq": 0.0, "adv": 0.0, "d": 0.0, "w": 0.0, "n": 0}
    ae.train()
    while ae_step < args.ae_updates:
        if ae_step == args.vq_warmup:                       # switch quantisation on
            with torch.no_grad():                           # encode batch by batch (memory)
                ae.vq.init_from(torch.cat([ae.encode(next(stream)) for _ in range(16)]))
            print(f"Warm-up finished at update {ae_step:,}: codebook initialised from encoder outputs")
        quantise = ae_step >= args.vq_warmup
        x = ml.augment_transpose(next(stream))
        lr = max(1e-5, args.lr * 0.9999 ** ae_step)
        for pg in opt_ae.param_groups:
            pg["lr"] = lr
        logits, idx, vq_loss, z = ae(x, quantise=quantise)
        rec = F.cross_entropy(logits.reshape(-1, ml.N_TOKENS), x.reshape(-1))
        use_adv = ae_step >= args.disc_start
        if use_adv:
            fake = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
            g_loss = -critic(fake).mean()
            w = adaptive_weight(rec, g_loss, ae.decoder.out.weight, args.disc_weight)
            loss = rec + vq_loss + w * g_loss
        else:
            g_loss, w = torch.zeros((), device=device), torch.zeros((), device=device)
            loss = rec + vq_loss
        opt_ae.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
        opt_ae.step()

        if use_adv:                                       # critic update (hinge loss)
            real = F.one_hot(x, ml.N_TOKENS).float()
            d_loss = F.relu(1 - critic(real)).mean() + F.relu(1 + critic(fake.detach())).mean()
            opt_c.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_c.step()
            run["d"] += d_loss.item()
        ae_step += 1
        if quantise and ae_step % args.restart_every == 0:
            ae.vq.restart_dead_codes(z.detach())
        run["rec"] += rec.item(); run["vq"] += vq_loss.item(); run["adv"] += g_loss.item()
        run["w"] += float(w); run["n"] += 1

        if ae_step % args.val_every == 0 or ae_step == args.ae_updates:
            v_ce, v_acc, v_use = eval_ae(ae, val_sub) if quantise else (math.inf, 0.0, 0.0)
            n = max(1, run.pop("n"))
            row = {"stage": 1, "update": ae_step, "lr": f"{lr:.2e}",
                   "train_recon_per_token": round(run["rec"] / n, 4), "vq_loss": round(run["vq"] / n, 4),
                   "adv_loss": round(run["adv"] / n, 4), "adv_weight": round(run["w"] / n, 4),
                   "critic_loss": round(run["d"] / n, 4),
                   "val_recon_per_token": round(v_ce, 4), "val_token_acc": round(v_acc, 4),
                   "codebook_usage": round(v_use, 4), "val_code_nll": "",
                   "sec_per_update": round((time.time() - t0) / args.val_every, 4)}
            ml.append_history(hist_path, row)
            print(row)
            if v_ce < best_ae:
                best_ae = v_ce
                ml.save_checkpoint(best_ae_path, ae=ae.state_dict(), update=ae_step,
                                   val_recon_per_token=v_ce, codebook_usage=v_use, config=vars(args))
            run, t0 = {"rec": 0.0, "vq": 0.0, "adv": 0.0, "d": 0.0, "w": 0.0, "n": 0}, time.time()
        if ae_step % args.ckpt_every == 0 or ae_step == args.ae_updates:
            save_last()
        if out_of_time():
            save_last()
            print(f"Time limit reached at autoencoder update {ae_step:,}: progress saved. "
                  "Rerun the same command to continue.")
            return

    # ======================= STAGE 2: Transformer prior over codes (frozen best autoencoder)
    ae.load_state_dict(ml.load_checkpoint(best_ae_path, device)["ae"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    t0, run = time.time(), {"nll": 0.0, "n": 0}
    prior.train()
    while p_step < args.prior_updates:
        x = ml.augment_transpose(next(stream))
        idx = encode_indices(ae, x)
        lr = args.lr_prior * 0.5 * (1 + math.cos(math.pi * p_step / args.prior_updates))
        for pg in opt_p.param_groups:
            pg["lr"] = lr
        nll = F.cross_entropy(prior(idx).reshape(-1, args.n_codes), idx.reshape(-1))
        opt_p.zero_grad(set_to_none=True)
        nll.backward()
        nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
        opt_p.step()
        p_step += 1
        run["nll"] += nll.item(); run["n"] += 1
        if p_step % args.val_every == 0 or p_step == args.prior_updates:
            v_nll = eval_prior(prior, ae, val_sub)
            n = max(1, run.pop("n"))
            row = {"stage": 2, "update": p_step, "lr": f"{lr:.2e}", "train_recon_per_token": "",
                   "vq_loss": "", "adv_loss": "", "adv_weight": "", "critic_loss": "",
                   "val_recon_per_token": "", "val_token_acc": "", "codebook_usage": "",
                   "val_code_nll": round(v_nll, 4),
                   "sec_per_update": round((time.time() - t0) / args.val_every, 4)}
            row["train_code_nll"] = round(run["nll"] / n, 4)
            ml.append_history(hist_path, {k: row[k] for k in row if k != "train_code_nll"})
            print(row)
            if v_nll < best_prior:
                best_prior = v_nll
                ml.save_checkpoint(best_prior_path, prior=prior.state_dict(), update=p_step,
                                   val_code_nll=v_nll, config=vars(args))
            run, t0 = {"nll": 0.0, "n": 0}, time.time()
        if p_step % args.ckpt_every == 0 or p_step == args.prior_updates:
            save_last()
        if out_of_time():
            save_last()
            print(f"Time limit reached at prior update {p_step:,}: progress saved. "
                  "Rerun the same command to continue.")
            return

    # ======================= generate from the selected autoencoder + prior
    samples_path = os.path.join(out, "generated.npz")
    if args.n_generate and not os.path.exists(samples_path):
        prior.load_state_dict(ml.load_checkpoint(best_prior_path, device)["prior"])
        prior.eval()
        torch.manual_seed(1000 + args.seed)
        chunks = []
        for i in range(0, args.n_generate, 500):
            codes = prior.sample(min(500, args.n_generate - i), device)
            chunks.append(ae.decode_indices(codes))
        samples = torch.cat(chunks).cpu().numpy().astype(np.uint8)
        np.savez_compressed(samples_path, samples=samples)
        midi_dir = os.path.join(out, "generated_midi")
        os.makedirs(midi_dir, exist_ok=True)
        for i in range(min(20, len(samples))):
            ml.tokens_to_midi(samples[i], os.path.join(midi_dir, f"vqgan_seed{args.seed}_{i:02d}.mid"))
        print(f"Saved {len(samples)} generated melodies to {samples_path} (20 as MIDI in {midi_dir})")
    print(f"Done. Best val reconstruction per token {best_ae:.4f}; best val code NLL {best_prior:.4f}")


if __name__ == "__main__":
    main()
