"""
Listening-test analysis (Section 4.5 and 4.6).

Input : the SoSci Survey CSV export (UTF-16, tab-separated, variable-label row included).
Output: results/listening_test/  (tables as CSV, a text report and Figure 4.6)

Design: each participant rated 20 clips, 5 drawn at random from each source
(human, VAE, GAN, VQ-GAN), on four 5-point statements (RT items 01-04).
Clip numbers (IV01_xx) map to sources through the fixed lists used in the
survey's PHP code, so the private key file is not needed here.

Usage:  python analyze_listening_test.py data_melodystudy_YYYY-MM-DD.csv [--out results/listening_test]
"""
import argparse
import itertools
import os
import textwrap
import warnings

import krippendorff
import statsmodels.formula.api as smf
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt  # noqa: E402

CLIPS = {
    "Human":  [2, 6, 8, 12, 15, 16, 20, 24, 26, 27, 31, 36, 38, 48, 57],
    "VAE":    [5, 9, 11, 18, 19, 23, 25, 28, 30, 37, 39, 45, 49, 54, 60],
    "GAN":    [3, 7, 10, 13, 17, 22, 32, 33, 34, 46, 50, 51, 53, 55, 56],
    "VQ-GAN": [1, 4, 14, 21, 29, 35, 40, 41, 42, 43, 44, 47, 52, 58, 59],
}
SOURCES = list(CLIPS)
SOURCE_OF = {c: s for s, cs in CLIPS.items() for c in cs}
ITEMS = {"pleasing": "Pleasing, well-formed melody",
         "coherent": "Notes belong together and lead somewhere",
         "rhythm": "Rhythm is steady and purposeful",
         "fresh": "Sounds fresh rather than predictable or copied"}
ITEM_KEYS = list(ITEMS)
OUTCOMES = ["overall"] + ITEM_KEYS
LABEL = {"overall": "Overall (mean of four statements)", **ITEMS}
MIN_LISTEN_S = 110      # 20 clips x 5.5 s: the time needed to hear each melody once
LOW_VAR = 0.25         # SD of a participant's 20 clip scores below this = almost no differentiation
RSI_FAST = 2.0          # SoSci's relative completion speed; > 2 = more than twice as fast as typical


def load(path):
    d = pd.read_csv(path, sep="\t", encoding="utf-16", skiprows=[1])
    d = d.replace([-1, -9], np.nan)
    return d


def gold_msi_mt(d):
    """Gold-MSI Musical Training, 7 items, 7-49. GM02_01 and GM02_02 are reverse-scored."""
    return (8 - d["GM02_01"]) + (8 - d["GM02_02"]) + d[["GM03", "GM04", "GM05", "GM06", "GM07"]].sum(axis=1, min_count=5)


def to_long(d):
    rows = []
    for _, r in d.iterrows():
        for pos in range(1, 21):
            clip = r.get(f"IV01_{pos:02d}")
            vals = [r.get(f"RT{pos:02d}_{k:02d}") for k in range(1, 5)]
            if pd.isna(clip) or any(pd.isna(v) for v in vals):
                continue
            clip = int(clip)
            rows.append({"case": int(r["CASE"]), "position": pos, "clip": clip, "source": SOURCE_OF[clip],
                         **dict(zip(ITEM_KEYS, map(float, vals)))})
    L = pd.DataFrame(rows)
    L["overall"] = L[ITEM_KEYS].mean(axis=1)
    return L


def rank_biserial_paired(x, y):
    """Matched-pairs rank-biserial correlation (Kerby, 2014): positive = x rated higher."""
    diff = np.asarray(x) - np.asarray(y)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    return (ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum()


def cronbach_alpha(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1))


def tests(P, label):
    """Friedman + pairwise Wilcoxon (Bonferroni, 6 pairs) on participant-by-source means."""
    out_f, out_w = [], []
    for o in OUTCOMES:
        W = P.pivot(index="case", columns="source", values=o)[SOURCES].dropna()
        n = len(W)
        chi2, p = stats.friedmanchisquare(*[W[s] for s in SOURCES])
        out_f.append({"sample": label, "outcome": o, "n": n, "chi2": chi2, "df": 3, "p": p,
                      "kendall_W": chi2 / (n * (len(SOURCES) - 1)),
                      **{f"mean_{s}": W[s].mean() for s in SOURCES},
                      **{f"sd_{s}": W[s].std(ddof=1) for s in SOURCES}})
        for a, b in itertools.combinations(SOURCES, 2):
            res = stats.wilcoxon(W[a], W[b], zero_method="wilcox", method="auto")
            out_w.append({"sample": label, "outcome": o, "pair": f"{a} vs {b}", "n": n,
                          "mean_diff": (W[a] - W[b]).mean(), "W": res.statistic, "p": res.pvalue,
                          "p_bonf": min(1.0, res.pvalue * 6), "r_rb": rank_biserial_paired(W[a], W[b])})
    return pd.DataFrame(out_f), pd.DataFrame(out_w)


def alpha_table(L, label):
    rows = []
    for o in OUTCOMES:
        M = L.pivot_table(index="case", columns="clip", values=o).to_numpy()
        level = "interval" if o == "overall" else "ordinal"
        rows.append({"sample": label, "outcome": o, "level": level,
                     "alpha": krippendorff.alpha(reliability_data=M, level_of_measurement=level),
                     "raters": M.shape[0], "clips": M.shape[1],
                     "mean_raters_per_clip": np.mean((~np.isnan(M)).sum(axis=0))})
    return pd.DataFrame(rows)


def figure(P, path):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    ink, muted, accent = "#191919", "#666666", "#257de0"
    rng = np.random.default_rng(0)
    for ax, o in zip(axes, ITEM_KEYS):
        W = P.pivot(index="case", columns="source", values=o)[SOURCES]
        for i, s in enumerate(SOURCES):
            v = W[s].dropna().to_numpy()
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=10, color="#9dc8f7", alpha=0.8,
                       linewidths=0, zorder=1)
            m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            ci = stats.t.ppf(0.975, len(v) - 1) * se
            ax.errorbar(i, m, yerr=ci, fmt="o", color=accent, ms=7, lw=2, capsize=4, zorder=3,
                        markeredgecolor="white", markeredgewidth=1.5)
            ax.text(i + 0.26, m, f"{m:.2f}", va="center", fontsize=8.5, color=ink)
        ax.set_xticks(range(4), SOURCES, fontsize=9, color=ink)
        ax.set_title(textwrap.fill(ITEMS[o], 26), fontsize=9.5, color=ink)
        ax.set_xlim(-0.5, 3.7)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors=muted)
    axes[0].set_ylabel("Mean rating per participant (1-5)", fontsize=9, color=ink)
    axes[0].set_ylim(0.8, 5.2)
    axes[0].set_yticks([1, 2, 3, 4, 5])
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="results/listening_test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = load(a.csv)
    d["MT"] = gold_msi_mt(d)
    L = to_long(d)
    n_rated = L.groupby("case").size()
    sd_all = L.groupby("case")[ITEM_KEYS].apply(lambda x: np.nanstd(x.to_numpy()))

    # ---------------- participant flags
    p = d.set_index("CASE")
    flags = pd.DataFrame(index=p.index)
    flags["clips_rated"] = n_rated.reindex(p.index).fillna(0).astype(int)
    flags["finished"] = (flags["clips_rated"] == 20) & (p["FINISHED"] == 1)
    flags["device"] = p["BG06"].map({1: "phone", 2: "tablet", 3: "computer"})
    flags["listening"] = p["BG07"].map({1: "over-ear", 2: "earbuds", 3: "speakers"})
    flags["MT"] = p["MT"]
    flags["listen_page_s"] = p["TIME005"]
    flags["rsi"] = p["TIME_RSI"]
    flags["rating_sd"] = sd_all.reindex(p.index)
    flags["straight_liner"] = flags["rating_sd"] == 0
    clip_sd = L.groupby("case")["overall"].std(ddof=0)
    flags["clip_score_sd"] = clip_sd.reindex(p.index)
    flags["low_variance"] = flags["clip_score_sd"] < LOW_VAR
    flags["fast"] = (flags["rsi"] > RSI_FAST) | (flags["listen_page_s"] < MIN_LISTEN_S)
    flags.to_csv(os.path.join(a.out, "participant_flags.csv"))

    complete = flags.index[flags["finished"]]
    main_ids = flags.index[flags["finished"] & ~flags["straight_liner"]]
    samples = {
        "main": main_ids,
        "all_completers": complete,
        "no_speakers": flags.index[flags["finished"] & ~flags["straight_liner"] & (flags["listening"] != "speakers")],
        "not_fast": flags.index[flags["finished"] & ~flags["straight_liner"] & ~flags["fast"]],
        "no_low_variance": flags.index[flags["finished"] & ~flags["low_variance"]],
    }

    L.to_csv(os.path.join(a.out, "ratings_long.csv"), index=False)
    P_all = L.groupby(["case", "source"])[OUTCOMES].mean().reset_index()

    F, Wx, A = [], [], []
    for name, ids in samples.items():
        P = P_all[P_all["case"].isin(ids)]
        f, w = tests(P, name)
        F.append(f), Wx.append(w)
        A.append(alpha_table(L[L["case"].isin(ids)], name))
    F, Wx, A = pd.concat(F), pd.concat(Wx), pd.concat(A)
    F.to_csv(os.path.join(a.out, "friedman.csv"), index=False)
    Wx.to_csv(os.path.join(a.out, "wilcoxon_pairs.csv"), index=False)
    A.to_csv(os.path.join(a.out, "krippendorff_alpha.csv"), index=False)

    Lm = L[L["case"].isin(main_ids)]
    Pm = P_all[P_all["case"].isin(main_ids)]

    # ---------------- per-clip means (for RQ2 clip-level correlation with features)
    clip_means = Lm.groupby(["clip", "source"])[OUTCOMES].mean()
    clip_means["n_ratings"] = Lm.groupby(["clip", "source"]).size()
    clip_means.reset_index().to_csv(os.path.join(a.out, "clip_ratings.csv"), index=False)

    # ---------------- musical training: does it change the human-vs-model gap?
    Wm = Pm.pivot(index="case", columns="source", values="overall")[SOURCES]
    mt = flags.loc[Wm.index, "MT"]
    mt_rows = []
    for s in SOURCES:
        rho, pv = stats.spearmanr(mt, Wm[s])
        mt_rows.append({"measure": f"mean rating, {s}", "rho": rho, "p": pv})
    for s in SOURCES[1:]:
        rho, pv = stats.spearmanr(mt, Wm["Human"] - Wm[s])
        mt_rows.append({"measure": f"Human minus {s}", "rho": rho, "p": pv})
    med = mt.median()
    hi, lo = Wm[mt > med], Wm[mt <= med]
    mt_df = pd.DataFrame(mt_rows)
    mt_df.to_csv(os.path.join(a.out, "musical_training.csv"), index=False)

    # ---------------- linear mixed model on every clip rating, partial responses included
    Lmm = L[~L["case"].isin(flags.index[flags["straight_liner"]])].copy()
    Lmm["one"] = 1
    mm_rows = []
    for o in OUTCOMES:
        fit = smf.mixedlm(f"{o} ~ C(source, Treatment('Human'))", Lmm, groups="one",
                          vc_formula={"case": "0 + C(case)", "clip": "0 + C(clip)"}).fit(reml=True)
        for s in SOURCES[1:]:
            k = f"C(source, Treatment('Human'))[T.{s}]"
            mm_rows.append({"outcome": o, "contrast": f"{s} - Human", "estimate": fit.params[k],
                            "ci_low": fit.conf_int().loc[k, 0], "ci_high": fit.conf_int().loc[k, 1],
                            "p": fit.pvalues[k]})
        vc = dict(zip(fit.model.exog_vc.names, fit.vcomp))
        mm_rows.append({"outcome": o, "contrast": "variance: participant / clip / residual",
                        "estimate": np.nan, "note": f"{vc['case']:.3f} / {vc['clip']:.3f} / {fit.scale:.3f}"})
    mm = pd.DataFrame(mm_rows)
    mm.to_csv(os.path.join(a.out, "mixed_model.csv"), index=False)
    mm_n = (Lmm["case"].nunique(), len(Lmm))

    # ---------------- other checks
    rho_pos, p_pos = stats.spearmanr(Lm["position"], Lm["overall"])
    item_alpha = cronbach_alpha(Lm[ITEM_KEYS])
    item_corr = Lm[ITEM_KEYS].corr(method="spearman")
    figure(Pm, os.path.join(a.out, "fig4_6_listening_ratings.png"))

    # ---------------- report
    f = F[F["sample"] == "main"].set_index("outcome")
    w = Wx[Wx["sample"] == "main"]
    lines = []
    P_ = lines.append
    P_("LISTENING TEST ANALYSIS")
    P_("=" * 70)
    P_(f"Started: {len(d)} records | rated at least one clip: {(flags['clips_rated'] > 0).sum()} | "
       f"completed all 20: {len(complete)}")
    sl = flags.index[flags["straight_liner"] & flags["finished"]].tolist()
    P_(f"Straight-liners (identical answer to all 80 ratings), excluded from main sample: {sl}")
    P_(f"Main sample: {len(main_ids)} participants, {len(Lm)} clip ratings "
       f"({len(Lm) // len(main_ids)} each; 5 per source)")
    fm = flags.loc[main_ids]
    P_(f"  Device: {fm['device'].value_counts().to_dict()} | Listening: {fm['listening'].value_counts().to_dict()}")
    P_(f"  Gold-MSI Musical Training: median {fm['MT'].median():.0f}, IQR {fm['MT'].quantile(.25):.0f}-"
       f"{fm['MT'].quantile(.75):.0f}, range {fm['MT'].min():.0f}-{fm['MT'].max():.0f}")
    P_(f"  Flagged fast (RSI > {RSI_FAST} or listening page < {MIN_LISTEN_S}s): "
       f"{fm.index[fm['fast']].tolist()}")
    P_(f"  Low-variance raters (SD of clip scores < {LOW_VAR}, all completers): "
       f"{flags.index[flags['finished'] & flags['low_variance']].tolist()}")
    P_(f"  Device-speaker listeners: {fm.index[fm['listening'] == 'speakers'].tolist()}")
    P_("")
    P_(f"Internal consistency of the four statements (clip level): Cronbach alpha = {item_alpha:.2f}")
    P_("Spearman correlations between statements:\n" + item_corr.round(2).to_string())
    P_(f"Order effect: Spearman rho(position, overall) = {rho_pos:.3f}, p = {p_pos:.3f}")
    P_("")
    P_("MEANS OF PARTICIPANT MEANS (SD), main sample")
    for o in OUTCOMES:
        P_(f"  {o:9s} " + "  ".join(f"{s}: {f.loc[o, f'mean_{s}']:.2f} ({f.loc[o, f'sd_{s}']:.2f})" for s in SOURCES))
    P_("")
    P_("FRIEDMAN TESTS (df = 3)")
    for name in samples:
        ff = F[F["sample"] == name]
        P_(f"  [{name}, n = {ff['n'].iloc[0]}]")
        for _, r in ff.iterrows():
            P_(f"    {r['outcome']:9s} chi2 = {r['chi2']:6.2f}, p = {r['p']:.4f}, Kendall W = {r['kendall_W']:.3f}")
    P_("")
    P_("PAIRWISE WILCOXON SIGNED-RANK (Bonferroni x6), main sample; r_rb > 0 = first source rated higher")
    for o in OUTCOMES:
        P_(f"  {o}")
        for _, r in w[w["outcome"] == o].iterrows():
            star = " *" if r["p_bonf"] < 0.05 else ""
            P_(f"    {r['pair']:17s} diff {r['mean_diff']:+.2f}  p_bonf = {r['p_bonf']:.4f}  r_rb = {r['r_rb']:+.2f}{star}")
    P_("")
    P_("KRIPPENDORFF'S ALPHA (raters x clips)")
    for _, r in A.iterrows():
        P_(f"  [{r['sample']}] {r['outcome']:9s} alpha = {r['alpha']:.3f} ({r['level']}; "
           f"{r['raters']} raters, {r['clips']} clips, {r['mean_raters_per_clip']:.1f} raters per clip)")
    P_("")
    P_(f"LINEAR MIXED MODEL (all non-straight-lining participants incl. partial: {mm_n[0]} people, "
       f"{mm_n[1]} clip ratings; random intercepts for participant and clip)")
    for _, r in mm.iterrows():
        if pd.isna(r["estimate"]):
            P_(f"  {r['outcome']:9s} {r['contrast']}: {r['note']}")
        else:
            P_(f"  {r['outcome']:9s} {r['contrast']:15s} {r['estimate']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] p = {r['p']:.3f}")
    P_("")
    P_("MUSICAL TRAINING (Spearman with Gold-MSI MT), main sample")
    for _, r in mt_df.iterrows():
        P_(f"  {r['measure']:22s} rho = {r['rho']:+.2f}, p = {r['p']:.3f}")
    P_(f"  Median split at MT = {med:.0f}: higher-trained n = {len(hi)}, lower n = {len(lo)}")
    for s in SOURCES:
        P_(f"    {s:7s} higher {hi[s].mean():.2f}  lower {lo[s].mean():.2f}")
    rep = "\n".join(lines)
    with open(os.path.join(a.out, "report.txt"), "w") as fh:
        fh.write(rep)
    print(rep)


if __name__ == "__main__":
    main()
