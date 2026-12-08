"""Figure for the voting-threshold analysis. Reads results.json (from voting_threshold.py).

    /Users/conny/miniconda3/envs/bst261/bin/python -I plot_pr_voting.py  ->  fig-pr-voting.png

Box-level proxy (box IoU > 0.5, no SAM), 64 MoNuSeg validation crops / 384 GT nuclei.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())
GT = R["setup"]["gt"]

# palette (dataviz reference palette, light mode)
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = {4: "#86b6ef", 8: "#5598e7", 16: "#2a78d6"}  # ordinal blue ramp, light end >= step 250

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
    "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def style(ax, grid="both"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def pr_path(tp, fp, n=24):
    """Achievable (recall, precision) path: linear in (FP, TP) between neighbouring thresholds, from m = max to 1."""
    T = np.concatenate([[0.0], np.asarray(tp, float)[::-1]])
    F = np.concatenate([[0.0], np.asarray(fp, float)[::-1]])
    rs, ps = [], []
    for i in range(len(T) - 1):
        s = np.linspace(0, 1, n)
        t, f = T[i] + s * (T[i + 1] - T[i]), F[i] + s * (F[i + 1] - F[i])
        ok = t + f > 0
        rs.append(t[ok] / GT)
        ps.append(t[ok] / (t[ok] + f[ok]))
    return np.concatenate(rs), np.concatenate(ps)


def voting(arm):
    c = R["voting_curves"][arm]["curve"]
    return [x["tp"] for x in c], [x["fp"] for x in c]


def kcurve(start, k):
    d = R["compute_matched_start_voting"]["k_curves"][start][f"k{k}"]
    return d["tp"], d["fp"]


def gpoint(key):
    g = R["greedy_points"][key]
    return g["box_recall"], g["box_precision"]


def iso_f1(ax, values, xlim, ylim):
    r = np.linspace(0.01, 1, 400)
    for f in values:
        p = f * r / (2 * r - f)
        ok = (p > 0) & (p <= 1.0)
        ax.plot(r[ok], p[ok], color=GRID, lw=1.0, zorder=0)
        # label where the contour leaves the top of the panel, else at the right edge
        rr = r[ok]
        pp = p[ok]
        inside = (rr >= xlim[0]) & (rr <= xlim[1]) & (pp >= ylim[0]) & (pp <= ylim[1])
        if inside.any():
            j = np.flatnonzero(inside)[-1]
            ax.text(rr[j] - 0.003, pp[j] + 0.006, f"F1 {f:.2f}", color=MUTED, fontsize=7.5, ha="right", va="bottom")


def mark(ax, xy, marker, color, label, hollow=False, size=8, z=5):
    kw = dict(marker=marker, ms=size, ls="none", zorder=z, label=label)
    if hollow:
        kw.update(mfc=SURF, mec=color, mew=1.8)
    else:
        kw.update(mfc=color, mec=SURF, mew=1.4)
    ax.plot(*xy, **kw)


def pr_panel(ax, start, points, title, xlim, ylim, mlabels):
    iso_f1(ax, (0.60, 0.65, 0.70), xlim, ylim)
    for k in (4, 8, 16):
        tp, fp = kcurve(start, k)
        r, p = pr_path(tp, fp)
        ax.plot(r, p, color=RAMP[k], lw=2.0 if k == 16 else 1.5, solid_capstyle="round", zorder=2,
                label=f"start, vote over {k} samples" if k < 16 else "start, vote over 16 samples")
    tp, fp = voting(start)
    rr = np.array(tp) / GT
    pp = np.array(tp) / np.maximum(np.array(tp) + np.array(fp), 1)
    ax.plot(rr, pp, "o", ms=3.2, color=RAMP[16], zorder=3)
    for m in mlabels:
        x, y = rr[m - 1], pp[m - 1]
        if xlim[0] < x < xlim[1] and ylim[0] < y < ylim[1]:
            ax.annotate(f"m={m}", (x, y), xytext=(5, 2), textcoords="offset points", fontsize=7.5, color=MUTED)
    one = R["voting_curves"][start]["single_sample_point"]
    mark(ax, (one["recall"], one["precision"]), "o", RAMP[4], "start, 1 sample (T=1)", hollow=True, size=7)
    for key, marker, color, label, hollow in points:
        mark(ax, gpoint(key), marker, color, label, hollow=hollow)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Recall (box IoU > 0.5)")
    ax.set_ylabel("Precision")
    ax.set_title(title, pad=8)
    style(ax)


fig = plt.figure(figsize=(17.5, 11.2))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], hspace=0.40, wspace=0.42,
                      left=0.045, right=0.975, top=0.87, bottom=0.07)

# ---- A: 9B
ax = fig.add_subplot(gs[0, 0])
pts9 = [("s9-h1c128:final", "s", BLUE, "start (SFT H1@128), greedy", False),
        ("g6x:final", "o", ORANGE, "GRPO-PQ (G6x), greedy", False),
        ("g8x:final", "^", ORANGE, "GRPO-PQ+count (G8x), greedy", False),
        ("q3a-obj025:final", "D", ORANGE, "GRPO-obj λ=0.25, greedy", False),
        ("q3a-obj050:final", "D", ORANGE, "GRPO-obj λ=0.5, greedy", True),
        ("c2x:final", "h", AQUA, "continued SFT (C2x), greedy", False)]
pr_panel(ax, "s9-h1c128", pts9, "A  9B: trained greedy answers sit on the\n    start's voting curve, not above it",
         (0.40, 0.76), (0.44, 1.0), (2, 3, 4, 5, 6, 8, 10))
ax.legend(loc="upper right", fontsize=7.6, handlelength=1.6, labelcolor=INK2, borderaxespad=0.2)

# ---- B: 27B
ax = fig.add_subplot(gs[0, 1])
pts27 = [("s27-h2c128:final", "s", BLUE, "start (SFT H2@128), greedy", False),
         ("g7:final", "o", ORANGE, "GRPO-PQ (G7), greedy", False),
         ("g7r:final", "o", ORANGE, "GRPO-PQ seed 43 (G7r), greedy", True),
         ("g9:final", "^", ORANGE, "GRPO-PQ+count (G9), greedy", False),
         ("g7b:final", "D", ORANGE, "G7 continued to 800 steps, greedy", True)]
pr_panel(ax, "s27-h2c128", pts27, "B  27B: GRPO greedy answers sit on or a little\n    above the start's 16-vote curve",
         (0.50, 0.80), (0.50, 1.06), (2, 3, 4, 7, 8, 10))
ax.legend(loc="upper right", fontsize=7.6, handlelength=1.6, labelcolor=INK2, borderaxespad=0.2)

# ---- C: forest, dTP at matched FP vs the start's 16-vote curve
ax = fig.add_subplot(gs[0, 2])
V = R["greedy_vs_start_voting"]
P = R["pooled_runs"]
rows = [("9B  (start H1@128)", None, None),
        ("start greedy", "s9-h1c128:final", BLUE), ("start greedy (unmerged)", "s9-h1c128:unmerged_sft_step128", BLUE),
        ("G6x  PQ", "g6x:final", ORANGE), ("G8x  PQ+count", "g8x:final", ORANGE),
        ("G8r  PQ+count, seed 43", "g8r:final", ORANGE), ("G12  PQ+count, T=1.3", "g12:final", ORANGE),
        ("obj  λ=0.25", "q3a-obj025:final", ORANGE), ("obj  λ=0.5", "q3a-obj050:final", ORANGE),
        ("mean, 6 GRPO runs", "POOL9", ORANGE), ("C2x  continued SFT", "c2x:final", AQUA),
        ("27B  (start H2@128)", None, None),
        ("start greedy", "s27-h2c128:final", BLUE), ("start greedy (unmerged)", "s27-h2c128:unmerged_sft_step128", BLUE),
        ("G7  PQ", "g7:final", ORANGE), ("G7r  PQ, seed 43", "g7r:final", ORANGE),
        ("G9  PQ+count", "g9:final", ORANGE), ("mean, 3 GRPO runs", "POOL27", ORANGE),
        ("G7b  G7 run to 800 steps", "g7b:final", ORANGE)]
y = 0
yt, yl = [], []
for label, key, color in rows:
    if key is None:
        y -= 0.35
        ax.text(-52, y, label, fontsize=8.6, color=INK, fontweight="semibold", va="center")
        y -= 0.85
        continue
    if key.startswith("POOL"):
        d = P["9B GRPO (G6x, G8x, G8r, G12, obj0.25, obj0.5)" if key == "POOL9" else "27B GRPO (G7, G7r, G9)"]
        d = d["mean_dTP_vs_start_voting_at_matched_FP"]
        v, (lo, hi) = d["value"], d["ci95"]
        ax.plot([lo, hi], [y, y], color=color, lw=2.6, solid_capstyle="round", zorder=3)
        ax.plot(v, y, marker="D", ms=8, mfc=color, mec=SURF, mew=1.4, zorder=4)
    else:
        d = V[key]["dTP_at_matched_FP"]
        v, (lo, hi) = d["value"], d["ci95"]
        ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3, alpha=0.9)
        ax.plot(v, y, marker="o", ms=7, mfc=color, mec=SURF, mew=1.2, zorder=4)
    ax.text(57, y, f"{v:+.0f}".replace("-", "\u2212"), fontsize=8, color=INK2, va="center", ha="right")
    yt.append(y)
    yl.append(label)
    y -= 1
ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=8.2)
ax.tick_params(axis="y", length=0)
ax.set_xlim(-52, 58)
ax.set_ylim(y + 0.3, 0.45)
ax.set_xlabel("Greedy TP minus the start's 16-vote curve TP at the same FP (of 384)")
ax.set_title("C  Distance from the start's voting curve (95% crop-bootstrap CI)\n"
             "    < 0 below the curve, 0 on it, > 0 above it", pad=8)
style(ax, grid="x")
ax.text(1.5, -0.05, "on the curve", fontsize=7.5, color=MUTED, ha="left", va="bottom")

# ---- D: 9B voting curves after training vs the start's
ax = fig.add_subplot(gs[1, 0])
xlim, ylim = (0.36, 0.80), (0.40, 1.0)
iso_f1(ax, (0.60, 0.65, 0.70), xlim, ylim)
for arm in ("g8x", "q3a-obj025", "q3a-obj050"):
    r, p = pr_path(*voting(arm))
    ax.plot(r, p, color=AXIS, lw=1.2, zorder=1)
for arm, color, label in (("s9-h1c128", BLUE, "start (SFT)"), ("g6x", ORANGE, "GRPO-PQ (G6x)"),
                          ("c2x", AQUA, "continued SFT (C2x)")):
    r, p = pr_path(*voting(arm))
    ax.plot(r, p, color=color, lw=2.0, zorder=3, label=f"{label}, vote over 16 samples")
    tp, fp = voting(arm)
    ax.plot(np.array(tp) / GT, np.array(tp) / np.maximum(np.array(tp) + np.array(fp), 1), "o", ms=3, color=color,
            zorder=4)
    # end of the curve = keep every cluster (m = 1)
ax.plot([], [], color=AXIS, lw=1.2, label="other GRPO rewards (G8x, obj λ=0.25, 0.5)")
for arm, color in (("g6x", ORANGE), ("q3a-obj025", AXIS)):
    tp, fp = voting(arm)
    ax.annotate("m=1: keep every\nbox any sample wrote" if arm == "g6x" else "", (tp[0] / GT, tp[0] / (tp[0] + fp[0])),
                xytext=(-8, -30), textcoords="offset points", fontsize=7.5, color=MUTED, ha="right",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8) if arm == "g6x" else None)
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_xlabel("Recall (box IoU > 0.5)")
ax.set_ylabel("Precision")
ax.set_title("D  9B voting curves after training: GRPO's curve is the same\n"
             "    curve cut short (lost the high-recall end), not a higher one", pad=8)
ax.legend(loc="upper right", fontsize=7.6, labelcolor=INK2, handlelength=1.6)
style(ax)

# ---- E: keep rate by start votes, TP vs FP clusters (9B start greedy vs G6x greedy)
ax = fig.add_subplot(gs[1, 1])
T = R["learned_threshold_test"]["by_greedy"]
strata = R["learned_threshold_test"]["strata"]
x = np.arange(len(strata))
for key, color, name in (("s9-h1c128:final", BLUE, "start greedy"), ("g6x:final", ORANGE, "GRPO-PQ (G6x) greedy")):
    rows_ = T[key]["keep_rate_by_start_votes"]
    tpk = [s["keep_rate_tp"] for s in rows_]
    fpk = [s["keep_rate_fp"] for s in rows_]
    ax.plot(x, tpk, color=color, lw=2.0, marker="o", ms=7, mfc=color, mec=SURF, mew=1.2, zorder=3,
            label=f"{name}: boxes on a real nucleus")
    ax.plot(x, fpk, color=color, lw=1.2, marker="o", ms=7, mfc=SURF, mec=color, mew=1.6, zorder=3,
            label=f"{name}: false boxes")
nt = [s["tp_clusters"] for s in T["s9-h1c128:final"]["keep_rate_by_start_votes"]]
nf = [s["fp_clusters"] for s in T["s9-h1c128:final"]["keep_rate_by_start_votes"]]
ax.set_xticks(x)
ax.set_xticklabels([f"{s}\n{a}/{b}" for s, a, b in zip(strata, nt, nf)], fontsize=7.6)
ax.set_xlabel("How many of the start's 16 samples drew this box   (bottom row: # real / # false boxes)")
ax.set_ylabel("Share kept in the greedy answer")
ax.set_ylim(-0.03, 1.05)
ax.set_title("E  9B: GRPO raises the vote bar for real and false boxes alike\n"
             "    (a stricter threshold on the start's own confidence)", pad=8)
ax.legend(loc="lower right", fontsize=7.6, labelcolor=INK2, handlelength=2.2)
style(ax)

# ---- F: odds ratio (keep real vs keep false, at equal start votes) relative to the start's own greedy answer
ax = fig.add_subplot(gs[1, 2])
PO = R["pooled_runs_log_or"]
rows = [("9B", None, None),
        ("G6x  PQ", "g6x:final", ORANGE), ("G8x  PQ+count", "g8x:final", ORANGE),
        ("G8r  PQ+count, seed 43", "g8r:final", ORANGE), ("G12  PQ+count, T=1.3", "g12:final", ORANGE),
        ("obj  λ=0.25", "q3a-obj025:final", ORANGE), ("obj  λ=0.5", "q3a-obj050:final", ORANGE),
        ("mean, 6 GRPO runs", "POOL9", ORANGE), ("C2x  continued SFT", "c2x:final", AQUA),
        ("27B", None, None),
        ("G7  PQ", "g7:final", ORANGE), ("G7r  PQ, seed 43", "g7r:final", ORANGE),
        ("G9  PQ+count", "g9:final", ORANGE), ("mean, 3 GRPO runs", "POOL27", ORANGE),
        ("G7b  G7 run to 800 steps", "g7b:final", ORANGE)]
y = 0
yt, yl = [], []
for label, key, color in rows:
    if key is None:
        y -= 0.35
        ax.text(np.log(1 / 7.5), y, label + "  (relative to the start's own greedy answer)", fontsize=8.6, color=INK,
                fontweight="semibold", va="center")
        y -= 0.85
        continue
    if key.startswith("POOL"):
        d = PO["9B GRPO (G6x, G8x, G8r, G12, obj0.25, obj0.5)" if key == "POOL9" else "27B GRPO (G7, G7r, G9)"]
        v, (lo, hi) = d["mean_log_or_minus_start_greedy"], d["ci95"]
        ax.plot([lo, hi], [y, y], color=color, lw=2.6, solid_capstyle="round", zorder=3)
        ax.plot(v, y, marker="D", ms=8, mfc=color, mec=SURF, mew=1.4, zorder=4)
    else:
        d = T[key]["log_or_minus_start_greedy"]
        v, (lo, hi) = d["value"], d["ci95"]
        ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3, alpha=0.9)
        ax.plot(v, y, marker="o", ms=7, mfc=color, mec=SURF, mew=1.2, zorder=4)
    ax.text(np.log(7.4), y, f"×{np.exp(v):.2f}", fontsize=8, color=INK2, va="center", ha="right")
    yt.append(y)
    yl.append(label)
    y -= 1
ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
ticks = [0.25, 0.5, 1, 2, 4]
ax.set_xticks(np.log(ticks))
ax.set_xticklabels([f"×{t:g}" for t in ticks])
ax.set_xlim(np.log(1 / 7.5), np.log(7.5))
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=8.2)
ax.tick_params(axis="y", length=0)
ax.set_ylim(y + 0.3, 0.45)
ax.set_xlabel("Odds ratio (keep real vs keep false, at equal start votes), relative to start greedy")
ax.set_title("F  Beyond the threshold: does training separate real from false\n"
             "    boxes better than the start's vote count?  ×1 = no", pad=8)
style(ax, grid="x")

fig.suptitle("Is GRPO's gain a learned confidence threshold?  Box voting over 16 sampled answers (T = 1) vs one greedy answer",
             x=0.045, y=0.975, ha="left", fontsize=13.5, fontweight="semibold", color=INK)
fig.text(0.045, 0.952,
         "64 MoNuSeg validation crops, 384 nuclei. Box-level proxy (box IoU > 0.5, one-to-one), not SAM-mask PQ. "
         "Voting: cluster the boxes of 16 samples (IoU > 0.5), keep clusters drawn by \u2265 m samples; "
         "between thresholds = randomised threshold.\nCIs: 2000 paired crop bootstraps. One training seed per run unless "
         "noted. Greedy = each model's final adapter (the weights that were sampled).", fontsize=8.6, color=INK2,
         ha="left", va="top", linespacing=1.5)
fig.savefig(HERE / "fig-pr-voting.png", dpi=150)
print("wrote", HERE / "fig-pr-voting.png")
