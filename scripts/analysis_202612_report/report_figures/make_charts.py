"""Chart figures for the capstone final talk (2026-12-03). Read-only on every source; writes PNGs + manifest here.

    /Users/conny/miniconda3/bin/python make_charts.py

Every plotted number is recomputed from the source files below. EXPECT holds the talk's fact-pack values and is
used ONLY for checking (tolerance 0.002 / exact counts); mismatches are printed and written to the manifest.
Validation crops only (64 crops, 384 nuclei). No test data, no network.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/conny/Desktop/RLVR")
RUNS = ROOT / "S-Seg-RLVR-/runs/grpo_20261020"
FABLE = ROOT / "local-notes/fable-baseline-20261201"
Q2A = ROOT / "local-notes/paper-1119/analysis/q2a-results"
Q5 = ROOT / "local-notes/paper-1119/analysis/q5-sft-misses/nuclei.csv"

# ---------------------------------------------------------------- style
PAPER, INK, INK2, GRID = "#ffffff", "#1d1b2e", "#5f5c6b", "#e7e3da"
GREY, BLUE, ORANGE, VIOLET = "#9a978d", "#2a78d6", "#eb6834", "#7a5cc9"
names = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Inter", "Helvetica Neue", "Arial") if f in names), "DejaVu Sans")
FS = 17  # base text size at 11 in wide (= 15.6 pt at 9 in wide after the same scaling onto the slide; labels are larger)
plt.rcParams.update({"font.family": FONT, "font.size": FS, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "hatch.linewidth": 1.6,
                     "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


def light(color, a=0.55):
    """Colour blended towards the paper background (opaque, so edges and hatches stay crisp)."""
    c, p = to_rgb(color), to_rgb(PAPER)
    return tuple(a * ci + (1 - a) * pi for ci, pi in zip(c, p))


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    path = HERE / name
    fig.savefig(path, dpi=300, facecolor=PAPER)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- data: greedy evals
GREEDY = {
    "9b_base": RUNS / "h1-9b-d4-sft448/before/completions.jsonl",
    "9b_sft128": RUNS / "h1-9b-d4-sft448/evaluations/step-128/completions.jsonl",
    "9b_sft512": RUNS / "h1-9b-d4-sft448/after/completions.jsonl",
    "9b_moresft": RUNS / "c2x-9b448c128-sftcont/after/completions.jsonl",
    "9b_rl_pq": RUNS / "g6x-9b448c128-pq/after/completions.jsonl",
    "9b_rl_pqcount": RUNS / "g8x-9b448c128-pqcount/after/completions.jsonl",
    "9b_rl_best": RUNS / "q4-obj008-s43-r250-9b448c128/after/completions.jsonl",
    "27b_base": RUNS / "h2-27b-d4-sft448/before/completions.jsonl",
    "27b_sft128": RUNS / "h2-27b-d4-sft448/evaluations/step-128/completions.jsonl",
    "27b_sft512": RUNS / "h2-27b-d4-sft448/after/completions.jsonl",
    "27b_rl_pq": RUNS / "g7-27b448c128-pq/after/completions.jsonl",
    "27b_rl_pqcount": RUNS / "g9-27b448c128-pqcount-try3/after/completions.jsonl",
    "fable": FABLE / "scores/greedy/per_crop.jsonl",
    "oracle": RUNS / "diag-oracle/oracle.json",
}


def greedy(path):
    if path.name == "oracle.json":
        recs = json.load(open(path))["tiny"]["records"]
    else:
        recs = [json.loads(line) for line in open(path)]
    assert len(recs) == 64, (path, len(recs))
    tp, fp, fn = (sum(r[k] for r in recs) for k in ("tp", "fp", "fn"))
    assert tp + fn == 384, (path, tp, fn)
    rq = tp / (tp + fp / 2 + fn / 2)
    sq = sum(r["sq"] * r["tp"] for r in recs if r["tp"]) / tp
    return dict(tp=tp, fp=fp, fn=fn, rq=rq, sq=sq, pq_pooled=rq * sq, pq_mean=sum(r["pq"] for r in recs) / 64)


G = {k: greedy(p) for k, p in GREEDY.items()}

# ---------------------------------------------------------------- data: 16-sample coverage
COVER = {
    "9b_sft128": Q2A / "s9-h1c128/tiles.jsonl", "9b_moresft": Q2A / "c2x/tiles.jsonl",
    "9b_rl_pq": Q2A / "g6x/tiles.jsonl", "9b_rl_pqcount": Q2A / "g8x/tiles.jsonl",
    "27b_sft128": Q2A / "s27-h2c128/tiles.jsonl", "27b_rl_pq": Q2A / "g7/tiles.jsonl",
    "27b_rl_pqcount": Q2A / "n2-g9/tiles.jsonl", "fable": FABLE / "scores/samples/tiles.jsonl",
}


def coverage(path):
    tiles = [json.loads(line) for line in open(path)]
    assert len(tiles) == 64 and all(t["samples"] == 16 for t in tiles), path
    n = hit = n_ns = hit_ns = 0
    for t in tiles:
        for gid, h in zip(t["gids"], t["hit_counts"]):
            sl = gid in t["slivers"]
            n += 1
            hit += h > 0
            n_ns += not sl
            hit_ns += (h > 0) and not sl
    assert n == 384, (path, n)
    return dict(n=n, hit=hit, n_whole=n_ns, hit_whole=hit_ns, union=hit / n, union_whole=hit_ns / n_ns)


C = {k: coverage(p) for k, p in COVER.items()}

# ---------------------------------------------------------------- data: never-found nuclei (q5 output + cross-check)
NUC = list(csv.DictReader(open(Q5)))
assert len(NUC) == 384
grp = lambda g, sliver=None: sum(r["group"] == g and (sliver is None or (r["sliver"] == "True") == sliver) for r in NUC)
NF = dict(found=grp("found"), rescued=grp("rescued"), stuck=grp("stuck"), stuck_sliver=grp("stuck", True),
          stuck_whole=grp("stuck", False), rescued_whole=grp("rescued", False), found_whole=grp("found", False),
          stuck_whole_touching=sum(r["group"] == "stuck" and r["sliver"] == "False" and r["touching"] == "True"
                                   for r in NUC))
NF["never_start"] = NF["rescued"] + NF["stuck"]
NF["whole_net_gain_more_sft"] = C["9b_moresft"]["hit_whole"] - C["9b_sft128"]["hit_whole"]

# ---------------------------------------------------------------- data: gap to ceiling (pooled)
best, orc = G["27b_rl_pq"], G["oracle"]
gap = orc["pq_pooled"] - best["pq_pooled"]
rq_first = orc["rq"] * best["sq"] - best["pq_pooled"]          # lift RQ first, SQ is the remainder
sq_first = best["rq"] * orc["sq"] - best["pq_pooled"]          # other ordering: lift SQ first
GAP = dict(best=best["pq_pooled"], oracle=orc["pq_pooled"], gap=gap, rq_part=rq_first, sq_part=gap - rq_first,
           rq_share=rq_first / gap, sq_share=1 - rq_first / gap,
           rq_share_other_order=1 - sq_first / gap, sq_share_other_order=sq_first / gap)

# ---------------------------------------------------------------- checks against the fact pack (never plotted)
EXPECT_GREEDY = {  # key: (per-crop mean PQ, TP, FP, FN, pooled RQ, SQ, PQ or None)
    "9b_base": (0.089, 48, 222, 336, .147, .665, .098), "9b_sft128": (0.456, 227, 127, 157, .615, .752, .463),
    "9b_sft512": (0.448, 231, 131, 153, None, None, None), "9b_moresft": (0.452, 236, 154, 148, .610, .753, .459),
    "9b_rl_pq": (0.474, 222, 88, 162, .640, .760, .486), "9b_rl_pqcount": (0.475, 238, 119, 146, None, None, None),
    "9b_rl_best": (0.493, 244, 111, 140, None, None, None), "27b_base": (0.188, 89, 183, 295, .271, .660, .179),
    "27b_sft128": (0.493, 245, 105, 139, .668, .747, .498), "27b_sft512": (0.497, 256, 113, 128, .680, .747, .508),
    "27b_rl_pq": (0.538, 255, 67, 129, .722, .756, .546), "27b_rl_pqcount": (0.498, 264, 114, 120, None, None, None),
    "fable": (0.271, 130, 226, 254, .351, .758, .266), "oracle": (0.773, 372, 10, 12, .971, .794, .771),
}
EXPECT_COVER = {"9b_sft128": (.789, .874), "9b_moresft": (.812, .880), "9b_rl_pq": (.719, .807),
                "9b_rl_pqcount": (.786, .868), "27b_sft128": (.831, .893), "27b_rl_pq": (.776, .840),
                "27b_rl_pqcount": (.828, .902), "fable": (.615, .687)}
EXPECT_NF = {"never_start": 81, "stuck": 48, "stuck_sliver": 31, "stuck_whole": 17, "whole_net_gain_more_sft": 2}
TOL = 0.002
problems = []


def check(name, got, want, exact=False):
    # the fact pack is rounded to 3 decimals, so compare after the same rounding
    bad = got != want if exact else abs(round(got, 3) - want) > TOL + 1e-9
    if bad:
        problems.append(f"MISMATCH {name}: recomputed {got:.4f} vs fact pack {want}")


for k, (pq, tp, fp, fn, rq, sq, pqp) in EXPECT_GREEDY.items():
    check(f"{k} mean PQ", G[k]["pq_mean"], pq)
    for nm, w in (("tp", tp), ("fp", fp), ("fn", fn)):
        check(f"{k} {nm}", G[k][nm], w, exact=True)
    for nm, w in (("rq", rq), ("sq", sq), ("pq_pooled", pqp)):
        if w is not None:
            check(f"{k} pooled {nm}", G[k][nm], w)
for k, (u, uw) in EXPECT_COVER.items():
    check(f"{k} coverage", C[k]["union"], u)
    check(f"{k} coverage no slivers", C[k]["union_whole"], uw)
for k, w in EXPECT_NF.items():
    check(f"never-found {k}", NF[k], w, exact=True)
# q5 groups must agree with the tiles files
if NF["found"] != C["9b_sft128"]["hit"] or NF["found"] + NF["rescued"] != C["9b_moresft"]["hit"] + sum(
        1 for r in NUC if r["group"] == "found" and r["hits_sft"] == "0"):
    problems.append("q5 nuclei.csv groups disagree with tiles.jsonl hit counts")
if abs(GAP["rq_share"] - 0.85) > 0.02:
    problems.append(f"NOTE gap share: fact pack says RQ explains ~85% of the gap to the ceiling; recomputed "
                    f"{GAP['rq_share']:.1%} when RQ is lifted first (SQ remainder {GAP['sq_share']:.1%}) and "
                    f"{GAP['rq_share_other_order']:.1%} when SQ is lifted first; ~85% is the mean of the two orderings "
                    f"({(GAP['rq_share'] + GAP['rq_share_other_order']) / 2:.1%}). The chart shows the RQ-first number.")
if NF["stuck_whole_touching"] != 7:
    problems.append(f"UNVERIFIED: the 7 touching / 5 faint / 5 elongated split of the {NF['stuck_whole']} whole "
                    f"never-found nuclei is not reproducible from q5 outputs (nuclei.csv has no faint/elongated label; "
                    f"its automatic 'touching' flag marks {NF['stuck_whole_touching']} of them). c6 therefore shows "
                    f"only slivers vs whole.")

# =============================================================== c1: PQ ladder
def c1():
    rows = [("No training", [("Qwen 9B", "9b_base", light(GREY)), ("Qwen 27B", "27b_base", GREY),
                             ("Claude Fable 5.2", "fable", VIOLET)]),
            ("After SFT", [("Qwen 9B", "9b_sft128", light(BLUE)), ("Qwen 27B", "27b_sft128", BLUE)]),
            ("After SFT + RL", [("Qwen 9B", "9b_rl_pq", light(ORANGE)), ("Qwen 27B", "27b_rl_pq", ORANGE)])]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y, ticks, labels = 0.0, [], []
    for title, items in rows:
        ax.text(-0.012, y - 0.02, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=FS + 1, fontweight="bold", color=INK)
        y += 0.85
        for label, key, color in items:
            v = G[key]["pq_mean"]
            ax.barh(y, v, height=0.72, color=color, zorder=3)
            ax.text(v + 0.012, y, f"{v:.2f}", va="center", ha="left", fontsize=FS + 3, fontweight="bold", color=INK)
            ticks.append(y)
            labels.append(label)
            y += 0.92
        y += 0.38
    ceil = G["oracle"]["pq_mean"]
    ax.axvline(ceil, color=INK, lw=2.6, ls=(0, (5, 3)), zorder=4)
    ax.text(ceil - 0.014, ticks[0] - 0.1, f"ceiling: perfect boxes\ninto SAM {ceil:.2f}", ha="right", va="center",
            fontsize=FS, color=INK, linespacing=1.25)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=FS, color=INK)
    ax.set_ylim(y - 0.6, -0.55)
    ax.set_xlim(0, 0.84)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Panoptic Quality (mean over 64 validation crops; higher is better)", fontsize=FS - 1)
    clean(ax, "x")
    ax.spines["left"].set_color(INK2)
    fig.subplots_adjust(left=0.205, right=0.985, top=0.985, bottom=0.135)
    return save(fig, "c1_ladder_pq.png")


# =============================================================== c2: RQ and SQ by stage
def c2():
    cats = ["Base", "SFT", "SFT+RL", "Ceiling"]
    k27 = ["27b_base", "27b_sft128", "27b_rl_pq", "oracle"]
    k9 = ["9b_base", "9b_sft128", "9b_rl_pq"]
    cols = [GREY, BLUE, ORANGE, INK]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, key, title in zip(axes, ("rq", "sq"), ("RQ: finding the right nuclei", "SQ: outlining the found ones")):
        vals = [G[k][key] for k in k27]
        ax.bar(range(4), vals, width=0.5, color=cols, zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.022, f"{v:.2f}", ha="center", va="bottom", fontsize=FS + 3, fontweight="bold", color=INK)
        for i, k in enumerate(k9):  # 9B: hollow markers in a lane right of each bar
            v = G[k][key]
            ax.plot(i + 0.47, v, "o", ms=13, mfc=PAPER, mec=cols[i], mew=3, zorder=5, clip_on=False)
            ax.text(i + 0.47, v - 0.05, f"{v:.2f}", ha="center", va="top", fontsize=FS - 3, color=INK2)
        v = G["fable"][key]
        ax.plot(-0.46, v, "D", ms=12, color=VIOLET, zorder=5)
        ax.text(-0.46, v + 0.05, f"Fable\n{v:.2f}", ha="center", va="bottom", fontsize=FS - 3, color=VIOLET,
                fontweight="bold", linespacing=1.1)
        ax.set_title(title, fontsize=FS + 2, fontweight="bold", color=INK, pad=14, loc="left")
        ax.set_xticks(range(4))
        ax.set_xticklabels(cats, fontsize=FS, color=INK)
        ax.set_xlim(-0.85, 3.6)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        clean(ax, "y")
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("score (pooled over 384 nuclei)", fontsize=FS - 1)
    handles = [Patch(color=INK2, label="Qwen 27B (bars)"),
               Line2D([], [], marker="o", ls="", ms=12, mfc=PAPER, mec=INK2, mew=3, label="Qwen 9B"),
               Line2D([], [], marker="D", ls="", ms=11, color=VIOLET, label="Claude Fable 5.2, no training")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS - 1, columnspacing=2.2,
               handletextpad=0.5, bbox_to_anchor=(0.53, -0.005))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.2, wspace=0.07)
    return save(fig, "c2_rq_sq_stages.png")


# =============================================================== c3: found vs false alarms
def c3():
    groups = [("Qwen 9B", [("SFT start", "9b_sft128", BLUE), ("+ more SFT", "9b_moresft", BLUE),
                           ("+ RL", "9b_rl_pq", ORANGE)]),
              ("Qwen 27B", [("SFT start", "27b_sft128", BLUE), ("+ more SFT", "27b_sft512", BLUE),
                            ("+ RL", "27b_rl_pq", ORANGE)])]
    fig, ax = plt.subplots(figsize=(11, 5))
    x, ticks, labels, w = 0.0, [], [], 0.4
    for gname, items in groups:
        x0 = x
        for label, key, color in items:
            tp, fp = G[key]["tp"], G[key]["fp"]
            ax.bar(x - w / 2, tp, width=w, color=color, zorder=3)
            ax.bar(x + w / 2, fp, width=w, color=light(color, 0.28), edgecolor=color, hatch="///", lw=2, zorder=3)
            ax.text(x - w / 2, tp + 5, f"{tp}", ha="center", va="bottom", fontsize=FS + 2, fontweight="bold", color=INK)
            ax.text(x + w / 2, fp + 5, f"{fp}", ha="center", va="bottom", fontsize=FS + 2, fontweight="bold", color=INK)
            ticks.append(x)
            labels.append(label)
            x += 1.08
        ax.text((x0 + x - 1.08) / 2, 322, gname, ha="center", va="bottom", fontsize=FS + 2, fontweight="bold", color=INK)
        x += 0.5
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=FS, color=INK)
    ax.set_ylim(0, 350)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_xlim(-0.6, x - 1.0)
    ax.set_ylabel("nuclei (of 384 in 64 crops)", fontsize=FS - 1)
    clean(ax, "y")
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=INK2, label="nuclei found (more is better)"),
               Patch(facecolor=light(INK2, 0.25), edgecolor=INK2, hatch="///", lw=2,
                     label="false alarms (fewer is better)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=FS - 1, columnspacing=2.5,
               bbox_to_anchor=(0.53, -0.005))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.97, bottom=0.21)
    return save(fig, "c3_found_vs_false.png")


# =============================================================== c4: coverage dot plot
def c4():
    groups = [("Qwen 9B", "9b_sft128", [("SFT start", "9b_sft128", BLUE), ("+ more SFT", "9b_moresft", BLUE),
                                        ("+ RL, PQ reward", "9b_rl_pq", ORANGE),
                                        ("+ RL, PQ + count reward", "9b_rl_pqcount", ORANGE)]),
              ("Qwen 27B", "27b_sft128", [("SFT start", "27b_sft128", BLUE), ("+ RL, PQ reward", "27b_rl_pq", ORANGE),
                                          ("+ RL, PQ + count reward", "27b_rl_pqcount", ORANGE)]),
              ("No training", None, [("Claude Fable 5.2", "fable", VIOLET)])]
    fig, ax = plt.subplots(figsize=(11, 5))
    y, ticks, labels = 0.0, [], []
    for gname, ref, items in groups:
        ys = [y + i for i in range(len(items))]
        ax.text(-0.82, (ys[0] + ys[-1]) / 2, gname, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=FS, fontweight="bold", color=INK)
        if ref:
            rv = C[ref]["union_whole"]
            ax.plot([rv, rv], [ys[0], ys[-1] + 0.38], color=BLUE, lw=2, ls=(0, (2, 2)), zorder=2)
        for (label, key, color), yy in zip(items, ys):
            v = C[key]["union_whole"]
            ax.plot([0.6, 1.0], [yy, yy], color=GRID, lw=1.2, zorder=1)
            if ref and key != ref:
                ax.plot([rv, v], [yy, yy], color=color, lw=5, alpha=0.45, solid_capstyle="butt", zorder=2)
            ax.plot(v, yy, "o", ms=17, color=color, mec=PAPER, mew=2, zorder=4)
            side = -1 if (ref and v < rv - 0.004) else 1
            ax.text(v + side * 0.013, yy, f"{v:.0%}", ha="left" if side > 0 else "right", va="center", fontsize=FS + 2,
                    fontweight="bold", color=INK)
            ticks.append(yy)
            labels.append(label)
        y = ys[-1] + 1.55
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=FS - 1, color=INK)
    ax.set_ylim(ticks[-1] + 0.6, -0.6)
    ax.set_xlim(0.6, 1.0)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("whole nuclei found at least once in 16 tries\n(note: axis starts at 60%)", fontsize=FS - 1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.45, right=0.955, top=0.985, bottom=0.15)
    return save(fig, "c4_coverage.png")


# =============================================================== c6: never-found nuclei
def c6():
    segs = [("found at least once\nin 16 tries", NF["found"], BLUE, "white"),
            ("found by a\nsecond model", NF["rescued"], light(BLUE, 0.5), INK),
            ("never found: cut by\ncrop edge (slivers)", NF["stuck_sliver"], GREY, INK),
            ("whole nuclei\nnever found", NF["stuck_whole"], INK, "white")]
    assert sum(s[1] for s in segs) == 384
    fig, ax = plt.subplots(figsize=(11, 3.6))
    left = 0
    for i, (label, n, color, tc) in enumerate(segs):
        ax.barh(0, n, left=left, height=0.62, color=color, edgecolor=PAPER, lw=2.5, zorder=3)
        mid = left + n / 2
        ax.text(mid, 0, f"{n}", ha="center", va="center", fontsize=FS + (12 if i == 0 else 4), fontweight="bold",
                color=tc, zorder=4)
        if i == 0:
            ax.text(mid, -0.5, label.replace("\n", " "), ha="center", va="bottom", fontsize=FS, color=INK)
        elif i == 2:  # slivers: label straight below
            ax.plot([mid, mid], [0.31, 0.47], color=INK2, lw=1.6, zorder=2)
            ax.text(mid, 0.5, label, ha="center", va="top", fontsize=FS - 1, color=INK, linespacing=1.15)
        else:  # rescued: above left; whole: above right
            tx = mid - 22 if i == 1 else mid + 22
            ax.plot([mid, tx], [-0.31, -0.47], color=INK2, lw=1.6, zorder=2)
            ax.text(tx, -0.5, label, ha="center", va="bottom", fontsize=FS - 1, color=INK, linespacing=1.15)
        left += n
    never = NF["never_start"]
    ax.text(0, 0.62, f"384 nuclei in 64 validation crops.\nQwen 9B after SFT never finds {never} of them "
            f"({never / 384:.0%}) in 16 tries.", ha="left", va="center", fontsize=FS - 1, color=INK2, linespacing=1.25)
    ax.set_xlim(-2, 432)
    ax.set_ylim(1.02, -1.05)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01)
    return save(fig, "c6_never_found.png")


# =============================================================== c7: gap to ceiling
def c7():
    fig, ax = plt.subplots(figsize=(11, 3.8))
    b, r, s = GAP["best"], GAP["rq_part"], GAP["sq_part"]
    ax.barh(0, b, height=0.6, color=ORANGE, zorder=3)
    ax.barh(0, r, left=b, height=0.6, color=INK, zorder=3)
    ax.barh(0, s, left=b + r, height=0.6, color=light(INK, 0.12), edgecolor=INK, hatch="///", lw=2, zorder=3)
    ax.text(b / 2, 0, f"best model today  {b:.2f}", ha="center", va="center", fontsize=FS + 3, fontweight="bold",
            color="white", zorder=4)
    ax.text(b + r / 2, 0, f"{GAP['rq_share']:.0%}", ha="center", va="center", fontsize=FS + 7, fontweight="bold",
            color="white", zorder=4)
    ax.text(b + r / 2, -0.4, f"better finding (RQ)\n+{r:.2f}", ha="center", va="bottom", fontsize=FS, color=INK,
            fontweight="bold", linespacing=1.2)
    ax.plot([b + r + s / 2, b + r + s / 2], [0.3, 0.42], color=INK2, lw=1.6)
    ax.text(b + r + s / 2, 0.45, f"better outlines (SQ)\n+{s:.2f} = {GAP['sq_share']:.0%}", ha="center", va="top",
            fontsize=FS, color=INK, linespacing=1.2)
    ax.text(GAP["oracle"] + 0.012, 0.0, f"ceiling\n{GAP['oracle']:.2f}", ha="left", va="center", fontsize=FS,
            color=INK, linespacing=1.2)
    ax.set_xlim(0, 0.95)
    ax.set_ylim(1.0, -0.98)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Panoptic Quality (pooled over 384 validation nuclei), Qwen 27B SFT + RL", fontsize=FS - 1)
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.99, bottom=0.2)
    return save(fig, "c7_gap_to_ceiling.png")


# =============================================================== run + manifest
S = lambda p: str(p)
gsrc = lambda *ks: [S(GREEDY[k]) for k in ks]
csrc = lambda *ks: [S(COVER[k]) for k in ks]
r3 = lambda v: round(float(v), 4)
FIGS = [
    (c1, "Per-crop mean PQ by training stage (no training / SFT / SFT+RL) for Qwen 9B and 27B, Claude Fable 5.2 "
         "zero-shot, and the oracle ceiling line.",
     "Each training stage lifts Panoptic Quality on the 64 validation crops, but SFT does most of the work and RL adds "
     "a small step; the best model is still well below what perfect boxes into SAM would give.",
     {k: r3(G[k]["pq_mean"]) for k in ("9b_base", "27b_base", "fable", "9b_sft128", "27b_sft128", "9b_rl_pq",
                                       "27b_rl_pq", "oracle")},
     gsrc("9b_base", "27b_base", "fable", "9b_sft128", "27b_sft128", "9b_rl_pq", "27b_rl_pq", "oracle"),
     "RL gains (+0.02 to +0.04) are of the same size as eval noise (about 0.03); SFT bars are the 128-step "
     "checkpoints RL starts from; Fable is one default-sampled answer per crop (temperature not settable)."),
    (c2, "Pooled RQ (detection) and SQ (outline quality) at Base, SFT, SFT+RL and Ceiling: 27B bars, 9B hollow "
         "markers, Fable violet diamond at Base.",
     "PQ = RQ x SQ. Outline quality (SQ) is about 0.75 for every trained model because SAM draws the outline; "
     "what training moves, and what still separates us from the ceiling, is detection (RQ).",
     {key: {k: r3(G[k][key]) for k in ("27b_base", "27b_sft128", "27b_rl_pq", "oracle", "9b_base", "9b_sft128",
                                       "9b_rl_pq", "fable")} for key in ("rq", "sq")},
     gsrc("27b_base", "27b_sft128", "27b_rl_pq", "oracle", "9b_base", "9b_sft128", "9b_rl_pq", "fable"),
     "Pooled over all 384 nuclei (not the per-crop mean used for the headline PQ). SQ is computed only over matched "
     "nuclei, so a model that finds few nuclei can still have a high SQ (Fable 0.76)."),
    (c3, "Greedy counts of nuclei found (TP) and false alarms (FP) for SFT start, more SFT, and RL, for 9B and 27B.",
     "More SFT finds a few more nuclei but also raises false alarms; RL with the PQ reward keeps roughly the same "
     "number found and cuts false alarms by about a third.",
     {k: {"found": G[k]["tp"], "false_alarms": G[k]["fp"]} for k in ("9b_sft128", "9b_moresft", "9b_rl_pq",
                                                                     "27b_sft128", "27b_sft512", "27b_rl_pq")},
     gsrc("9b_sft128", "9b_moresft", "9b_rl_pq", "27b_sft128", "27b_sft512", "27b_rl_pq"),
     "'+ more SFT' is the steps-matched control c2x for 9B but the same SFT run at 512 steps for 27B (no separate 27B "
     "control run in the listed sources). One seed per bar; steps-matched, not compute-matched."),
    (c4, "Dot plot of coverage without slivers (share of whole nuclei hit by at least 1 of 16 sampled answers), with "
         "each model's SFT start as a dotted reference.",
     "RL with the PQ reward narrows what the model ever tries (coverage drops below the SFT start); adding a count "
     "term to the reward keeps coverage. Dotted line = that model's SFT start.",
     {k: r3(C[k]["union_whole"]) for k in COVER} | {"n_whole_nuclei": C["9b_sft128"]["n_whole"]},
     csrc(*COVER),
     "Dot plot with an axis that starts at 60%, not bars from zero. Hit = box IoU > 0.5 (no SAM). One seed per arm; "
     "Fable's 16 answers are default-sampled (temperature not settable), Qwen's are at T = 1."),
    (c6, "Stacked bar of all 384 validation nuclei for the 9B SFT model: found in 16 tries, rescued by more SFT, "
         "still never found (slivers vs whole nuclei).",
     f"Of the {NF['never_start']} nuclei the 9B SFT model never finds in 16 tries, more SFT rescues {NF['rescued']}; "
     f"of the {NF['stuck']} that remain, {NF['stuck_sliver']} are slivers cut by the crop edge and only "
     f"{NF['stuck_whole']} are whole nuclei.",
     {k: NF[k] for k in ("found", "rescued", "stuck_sliver", "stuck_whole", "never_start", "stuck")},
     [S(Q5), S(COVER["9b_sft128"]), S(COVER["9b_moresft"])],
     "The finer split of the 17 whole nuclei (touching / faint / elongated) could not be recomputed from files and is "
     "not shown. 'Rescued' is gross: more SFT also loses some nuclei the start found (net gain on whole nuclei is "
     f"+{NF['whole_net_gain_more_sft']})."),
    (c7, "Bar from the best model's pooled PQ (27B SFT+RL) to the oracle pooled PQ, split into the part closed by "
         "oracle-level detection (RQ) and the remainder from outlines (SQ).",
     f"Raising detection (RQ) to the ceiling's level while keeping today's outlines would close "
     f"{GAP['rq_share']:.0%} of the gap; better outlines (SQ) account for the remaining {GAP['sq_share']:.0%}. "
     f"Lifting SQ first instead gives {GAP['rq_share_other_order']:.0%} / {GAP['sq_share_other_order']:.0%}.",
     {k: r3(v) for k, v in GAP.items()},
     gsrc("27b_rl_pq", "oracle"),
     "The split depends on the order of the two steps (83% or 88% for detection); pooled PQ, validation crops only."),
]

manifest = {"script": S(HERE / "make_charts.py"), "font": FONT, "dpi": 200,
            "data": "64 MoNuSeg validation crops, 384 nuclei; no test data read", "figures": [], "problems": problems}
for fn, what, caption, numbers, sources, caveat in FIGS:
    path = fn()
    w, h = Image.open(path).size
    manifest["figures"].append(dict(path=S(path), what=what, caption=caption, width_px=w, height_px=h,
                                    numbers_shown=numbers, sources=sources, caveat=caveat))
    print(f"{path.name}: {w}x{h}")
(HERE / "charts_manifest.json").write_text(json.dumps(manifest, indent=1))
print("font:", FONT)
print("gap:", {k: round(v, 4) for k, v in GAP.items()})
print("never-found:", NF)
print("problems:" if problems else "no mismatches vs fact pack")
for p in problems:
    print(" -", p)
