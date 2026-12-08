"""Q6 (read-only): split PQ into detection (RQ) and outline quality (SQ) for every greedy eval on the 64 MoNuSeg
validation crops at 448 px, plus Claude Fable 5.2 (same prompt, image, parser and SAM) and the oracle.

    python3 q6_rq_sq.py  ->  q6-rq-sq/{rq_sq.csv, rq_sq.json, rq_sq.png}

Pooled over all crops: RQ = TP / (TP + FP/2 + FN/2), SQ = summed matched IoU / TP (per-crop sq * tp), PQ = RQ * SQ.
The per-crop mean PQ that the eval summaries report is listed next to it; the two differ slightly.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "q6-rq-sq"
OUT.mkdir(exist_ok=True)
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
FABLE = Path("/Users/conny/Desktop/RLVR/local-notes/fable-baseline-20261201/scores/greedy/per_crop.jsonl")

ROWS = [  # (group, label, per-crop records)
    ("Qwen3.5-9B", "Base, no training", RUNS / "h1-9b-d4-sft448/before/completions.jsonl"),
    ("Qwen3.5-9B", "SFT (GRPO start)", RUNS / "h1-9b-d4-sft448/evaluations/step-128/completions.jsonl"),
    ("Qwen3.5-9B", "SFT, 512 steps", RUNS / "h1-9b-d4-sft448/after/completions.jsonl"),
    ("Qwen3.5-9B", "SFT + more SFT (control)", RUNS / "c2x-9b448c128-sftcont/after/completions.jsonl"),
    ("Qwen3.5-9B", "SFT + GRPO, PQ reward", RUNS / "g6x-9b448c128-pq/after/completions.jsonl"),
    ("Qwen3.5-9B", "SFT + GRPO, PQ + count", RUNS / "g8x-9b448c128-pqcount/after/completions.jsonl"),
    ("Qwen3.5-9B", "SFT + GRPO, obj λ0.08 *", RUNS / "q4-obj008-s43-r250-9b448c128/after/completions.jsonl"),
    ("Qwen3.6-27B", "Base, no training", RUNS / "h2-27b-d4-sft448/before/completions.jsonl"),
    ("Qwen3.6-27B", "SFT (GRPO start)", RUNS / "h2-27b-d4-sft448/evaluations/step-128/completions.jsonl"),
    ("Qwen3.6-27B", "SFT, 512 steps", RUNS / "h2-27b-d4-sft448/after/completions.jsonl"),
    ("Qwen3.6-27B", "SFT + GRPO, PQ reward", RUNS / "g7-27b448c128-pq/after/completions.jsonl"),
    ("Qwen3.6-27B", "SFT + GRPO, PQ + count", RUNS / "g9-27b448c128-pqcount-try3/after/completions.jsonl"),
    ("Claude Fable 5.2", "No training, same prompt", FABLE),
    ("Ceiling", "Oracle: true boxes into SAM", None),
]


def records(path):
    if path is None:
        return json.load(open(RUNS / "diag-oracle/oracle.json"))["tiny"]["records"]
    return [json.loads(line) for line in open(path)]


table = []
for group, label, path in ROWS:
    recs = records(path)
    assert len(recs) == 64, (label, len(recs))
    tp = sum(r["tp"] for r in recs)
    fp = sum(r["fp"] for r in recs)
    fn = sum(r["fn"] for r in recs)
    iou = sum(r["sq"] * r["tp"] for r in recs if r["tp"])
    rq = tp / (tp + fp / 2 + fn / 2)
    sq = iou / tp
    table.append(dict(group=group, label=label, tp=tp, fp=fp, fn=fn, rq=round(rq, 4), sq=round(sq, 4),
                      pq_pooled=round(rq * sq, 4), pq_mean=round(sum(r["pq"] for r in recs) / 64, 4),
                      source=str(path) if path else str(RUNS / "diag-oracle/oracle.json")))

with open(OUT / "rq_sq.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
(OUT / "rq_sq.json").write_text(json.dumps(table, indent=1))

# Dot plot: one row per model, three marks (PQ, RQ, SQ) on a shared 0-1 axis.
INK, INK2, MUTED, GRID, SURFACE = "#1f1f1e", "#5c5b55", "#8a897f", "#e6e5e0", "#fcfcfb"
SERIES = [("PQ (overall)", "pq_pooled", "#2a78d6", "D", 70),
          ("RQ (detection: right nuclei, few false alarms)", "rq", "#eb6834", "o", 55),
          ("SQ (outline quality of found nuclei)", "sq", "#1baf7a", "s", 50)]
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10})
fig, ax = plt.subplots(figsize=(10, 7.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
ypos, y, last = [], 0.0, None
for row in table:
    if last is not None and row["group"] != last:
        y += 0.7  # gap between model groups
    ypos.append(y)
    last = row["group"]
    y += 1
for row, yy in zip(table, ypos):
    lo = min(row["rq"], row["sq"], row["pq_pooled"])
    hi = max(row["rq"], row["sq"], row["pq_pooled"])
    ax.plot([lo, hi], [yy, yy], color=GRID, lw=2, zorder=1)
for name, key, color, marker, size in SERIES:
    ax.scatter([r[key] for r in table], ypos, s=size, marker=marker, color=color, edgecolor=SURFACE, linewidth=1.5,
               zorder=3, label=name)
for row, yy in zip(table, ypos):
    ax.text(row["pq_pooled"] - 0.018, yy, f"{row['pq_pooled']:.2f}", ha="right", va="center", fontsize=9, color=INK)
ax.set_yticks(ypos)
ax.set_yticklabels([r["label"] for r in table], color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 1.0)
ax.set_xlabel("score (pooled over 64 validation crops, 384 nuclei)", color=INK2)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=INK2)
groups = {}
for row, yy in zip(table, ypos):
    groups.setdefault(row["group"], []).append(yy)
for group, ys in groups.items():
    ax.text(-0.36, min(ys) - 0.55, group, transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=INK)
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, fontsize=9, labelcolor=INK2,
          handletextpad=0.3, columnspacing=1.2)
fig.text(0.01, 0.985, "Detection, not outlines, is what separates our models from the ceiling", fontsize=13,
         fontweight="bold", color=INK, va="top")
fig.text(0.01, 0.01, "PQ = RQ × SQ. Same 64 MoNuSeg validation crops, prompt, 448 px image, parser and frozen SAM2.1-tiny "
         "for every row; single answer per crop\n(greedy for Qwen; Fable allows no temperature, so one default-sampled "
         "answer). * best of the 9B GRPO arms, picked on these same crops.", fontsize=8, color=MUTED)
fig.subplots_adjust(left=0.27, right=0.98, top=0.9, bottom=0.11)
fig.savefig(OUT / "rq_sq.png", dpi=200, facecolor=SURFACE)
for r in table:
    print(f"{r['group']:16s} {r['label']:28s} RQ {r['rq']:.3f}  SQ {r['sq']:.3f}  PQ {r['pq_pooled']:.3f} "
          f"(mean {r['pq_mean']:.3f})  TP/FP/FN {r['tp']}/{r['fp']}/{r['fn']}")
