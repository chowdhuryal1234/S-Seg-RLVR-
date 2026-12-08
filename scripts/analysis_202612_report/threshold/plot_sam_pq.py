"""SAM-mask PQ of voted answers vs greedy answers. Reads sam_results.json (from sam_check.py).

    /Users/conny/miniconda3/envs/bst261/bin/python -I plot_sam_pq.py  ->  fig-sam-pq-voting.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "sam_results.json").read_text())
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
    "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def style(ax, grid="both"):
    ax.grid(True, axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def curve(arm):
    return np.array([c["mean_pq"] for c in S["voting"][arm]["curve"]])


fig = plt.figure(figsize=(17, 5.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.42, left=0.05, right=0.975, top=0.78, bottom=0.13)
m = np.arange(1, 17)
for i, (name, start, arm, arm_label, refs) in enumerate([
        ("9B", "s9-h1c128", "g6x", "GRPO-PQ (G6x)",
         [("s9-h1c128:final", BLUE, "start greedy"), ("q3a-obj025:final", ORANGE, "best 9B GRPO greedy (obj λ=0.25)")]),
        ("27B", "s27-h2c128", "g7", "GRPO-PQ (G7)",
         [("s27-h2c128:final", BLUE, "start greedy"), ("g7:final", ORANGE, "G7 greedy")])]):
    ax = fig.add_subplot(gs[0, i])
    for key, color, label in refs:
        v = S["greedy"][key]["mean_pq"]
        ax.axhline(v, color=color, lw=1.0, alpha=0.8, zorder=1, label=f"{label}: {v:.3f}")
    ax.plot(m, curve(start), color=BLUE, lw=2.0, marker="o", ms=5.5, mfc=BLUE, mec=SURF, mew=1.0, zorder=3,
            label="start (SFT), vote over 16 samples")
    ax.plot(m, curve(arm), color=ORANGE, lw=1.6, marker="o", ms=5, mfc=SURF, mec=ORANGE, mew=1.4, zorder=3,
            label=f"{arm_label}, vote over 16 samples")
    best = S["voting"][start]["best_mean_pq"]
    ax.annotate(f"start's best vote: m={best['m']}, PQ {best['mean_pq']:.3f}\n"
                f"(m chosen leave-one-crop-out: {S['voting'][start]['loo_cv_mean_pq']:.3f})",
                (best["m"], best["mean_pq"]), xytext=(best["m"] + 0.6, best["mean_pq"] - 0.14), textcoords="data",
                fontsize=7.8, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_xlim(0.5, 16.5)
    ax.set_xlabel("Vote threshold m: keep a box if at least m of 16 samples drew it")
    ax.set_ylabel("Mean PQ (SAM2.1-tiny masks)")
    ax.set_title(f"{'AB'[i]}  {name}: the start's voted answer, scored with real SAM masks", pad=8)
    ax.legend(loc="lower center", fontsize=7.8, labelcolor=INK2, handlelength=1.8)
    style(ax)

# ---- C: greedy PQ minus the start's best 16-vote PQ (paired bootstrap CI)
ax = fig.add_subplot(gs[0, 2])
C = S["comparisons"]
rows = [("9B  (start H1@128)", None, None),
        ("start greedy", "start 9B: voting(best m) - start greedy", BLUE),
        ("G6x  PQ", "start 9B voting(best m) - g6x greedy", ORANGE),
        ("G8x  PQ+count", "start 9B voting(best m) - g8x greedy", ORANGE),
        ("G8r  PQ+count, seed 43", "start 9B voting(best m) - g8r greedy", ORANGE),
        ("G12  PQ+count, T=1.3", "start 9B voting(best m) - g12 greedy", ORANGE),
        ("obj  λ=0.25", "start 9B voting(best m) - q3a-obj025 greedy", ORANGE),
        ("obj  λ=0.5", "start 9B voting(best m) - q3a-obj050 greedy", ORANGE),
        ("C2x  continued SFT", "start 9B voting(best m) - c2x greedy", AQUA),
        ("27B  (start H2@128)", None, None),
        ("start greedy", "start 27B: voting(best m) - start greedy", BLUE),
        ("G7  PQ", "start 27B voting(best m) - g7 greedy", ORANGE),
        ("G7r  PQ, seed 43", "start 27B voting(best m) - g7r greedy", ORANGE),
        ("G9  PQ+count", "start 27B voting(best m) - g9 greedy", ORANGE),
        ("G7b  G7 run to 800 steps", "start 27B voting(best m) - g7b greedy", ORANGE)]
y, yt, yl = 0, [], []
for label, key, color in rows:
    if key is None:
        y -= 0.35
        ax.text(-0.075, y, label, fontsize=8.6, color=INK, fontweight="semibold", va="center")
        y -= 0.85
        continue
    d = C[key]
    v, (lo, hi) = -d["value"], (-d["ci95"][1], -d["ci95"][0])  # greedy minus voting
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=3)
    ax.plot(v, y, marker="o", ms=7, mfc=color, mec=SURF, mew=1.2, zorder=4)
    ax.text(0.074, y, f"{v:+.3f}".replace("-", "−"), fontsize=8, color=INK2, va="center", ha="right")
    yt.append(y)
    yl.append(label)
    y -= 1
ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=8.2)
ax.tick_params(axis="y", length=0)
ax.set_xlim(-0.075, 0.075)
ax.set_ylim(y + 0.3, 0.45)
ax.set_xlabel("Greedy mean PQ minus the start's best 16-vote mean PQ (SAM masks)")
ax.set_title("C  Is one greedy answer better than the start's vote?\n"
             "    > 0: yes; 95% paired crop-bootstrap CI", pad=8)
style(ax, grid="x")

fig.suptitle("Real SAM-mask PQ: 16-sample box voting on the SFT start vs one greedy answer of each trained model",
             x=0.05, y=0.975, ha="left", fontsize=12.5, fontweight="semibold", color=INK)
fig.text(0.05, 0.915, "64 MoNuSeg validation crops, 384 nuclei. SAM2.1-tiny on CPU, same checkpoint as training; it "
         "reproduces every logged GPU greedy result (0 TP/FP/FN mismatches in 13 files). Voted prompt = median box + "
         "median point of a cluster. Best m is picked on the same crops (in-sample).", fontsize=8.6, color=INK2,
         ha="left")
fig.savefig(HERE / "fig-sam-pq-voting.png", dpi=150)
print("wrote", HERE / "fig-sam-pq-voting.png")
