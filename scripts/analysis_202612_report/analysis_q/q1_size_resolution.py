"""Q1a + Q1b: per-nucleus recall by size and resolution, and precision/recall over SFT steps. CPU only.

    /Users/conny/miniconda3/bin/python q1_size_resolution.py  ->  q1.json, fig-q1a-size-resolution.png, fig-q1b-sft-dynamics.png

Matching is box-level: each predicted box (crop pixels, `converted_objects`) is matched one-to-one to ground-truth
tight boxes from the instance mask by Hungarian assignment, and a pair counts if box IoU > 0.5. This is a proxy for
the official SAM-mask PQ matching (r = 0.89 in MECHANISM.md), not the official TP count.
All runs: same 64 validation crops (384 GT nuclei), greedy decoding, SFT 512 steps, lr 1e-4, D4, rank 16, seed 42.
The only difference between runs of one model is the input resolution (min_pixels).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs")
STAGES = ["before", "evaluations/step-128", "evaluations/step-256", "evaluations/step-384", "after"]
STEP = {"before": 0, "evaluations/step-128": 128, "evaluations/step-256": 256, "evaluations/step-384": 384, "after": 512}
ARMS = {
    "9B 224px": RUNS / "sft_20261017/h200-53586843-2/9b/d4",
    "9B 448px": RUNS / "grpo_20261020/h1-9b-d4-sft448",
    "9B 672px": RUNS / "grpo_20261020/h3-9b-d4-sft672",
    "27B 224px": RUNS / "sft_20261017/h200-53586843-3/27b/d4",
    "27B 448px": RUNS / "grpo_20261020/h2-27b-d4-sft448",
}


def gt_for(crop):
    m = np.array(Image.open(DATA / crop["mask_path"]))
    out = []
    for iid in crop["instance_ids"]:
        ys, xs = np.nonzero(m == iid)
        if not len(xs):
            continue
        out.append({"id": iid, "area": int(len(xs)), "box": (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
                    "truncated": iid in crop.get("truncated_instance_ids", [])})
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gts, preds):
    """Return set of matched GT indices and number of matched predictions."""
    if not gts or not preds:
        return set(), 0
    M = np.array([[iou(g["box"], p) for p in preds] for g in gts])
    r, c = linear_sum_assignment(-M)
    hit = {i for i, j in zip(r, c) if M[i, j] > 0.5}
    return hit, len(hit)


crops = [json.loads(l) for l in open(DATA / "validation.jsonl")]
GT = {c["id"]: gt_for(c) for c in crops}
areas = np.array([g["area"] for gs in GT.values() for g in gs])
EDGES = np.quantile(areas, [0, 0.25, 0.5, 0.75, 1.0])
EDGES[-1] += 1
BIN_NAMES = [f"{int(EDGES[i])}-{int(EDGES[i + 1]) - 1} px" for i in range(4)]


def evaluate(path):
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(path)}
    tp = npred = 0
    per = []  # (area, truncated, hit)
    for cid, gts in GT.items():
        r = rows.get(cid)
        preds = [o["box"] for o in (r or {}).get("converted_objects") or []]
        preds = [p for p in preds if p[2] > p[0] and p[3] > p[1]]
        hit, k = match(gts, preds)
        tp += k
        npred += len(preds)
        per += [(g["area"], g["truncated"], i in hit) for i, g in enumerate(gts)]
    ngt = len(per)
    per = np.array(per, dtype=float)
    b = np.digitize(per[:, 0], EDGES[1:-1])
    by_bin = [float(per[b == i, 2].mean()) for i in range(4)]
    full = per[per[:, 1] == 0]
    bf = np.digitize(full[:, 0], EDGES[1:-1])
    by_bin_complete = [float(full[bf == i, 2].mean()) if (bf == i).any() else None for i in range(4)]
    return {"tp": tp, "pred": npred, "gt": ngt, "recall": tp / ngt, "precision": tp / npred if npred else 0.0,
            "boxes_per_crop": npred / len(GT), "recall_by_size": by_bin, "recall_by_size_complete_only": by_bin_complete,
            "n_by_size": [int((b == i).sum()) for i in range(4)]}


out = {"size_bins": BIN_NAMES, "arms": {}}
for arm, root in ARMS.items():
    out["arms"][arm] = {}
    for st in STAGES:
        p = root / st / "completions.jsonl"
        if p.exists():
            out["arms"][arm][STEP[st]] = evaluate(p)
(HERE / "q1.json").write_text(json.dumps(out, indent=1))

# ---- print
print("size bins (quartiles of 384 GT areas):", BIN_NAMES)
for arm, st in out["arms"].items():
    for s, r in st.items():
        print(f"{arm:10s} step {s:3d}  P {r['precision']:.3f} R {r['recall']:.3f} boxes/crop {r['boxes_per_crop']:.2f} "
              f"TP {r['tp']:3d}  recall by size {[round(x, 2) for x in r['recall_by_size']]}")

# ---- fig Q1a: recall by size at the end of SFT
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, model in zip(axes, ["9B", "27B"]):
    arms = [a for a in ARMS if a.startswith(model + " ")]
    w = 0.8 / len(arms)
    for k, a in enumerate(arms):
        r = out["arms"][a][512]
        ax.bar(np.arange(4) + k * w, r["recall_by_size"], w, label=f"{a.split()[1]} (R {r['recall']:.2f})")
    ax.set_xticks(np.arange(4) + w * (len(arms) - 1) / 2, ["smallest\n" + BIN_NAMES[0], BIN_NAMES[1], BIN_NAMES[2],
                                                            "largest\n" + BIN_NAMES[3]], fontsize=8)
    ax.set_title(f"Qwen {model}: recall by nucleus size after SFT")
    ax.legend(fontsize=8)
axes[0].set_ylabel("recall (box IoU > 0.5)")
fig.tight_layout()
fig.savefig(HERE / "fig-q1a-size-resolution.png", dpi=150)

# ---- fig Q1b: dynamics
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for a, st in out["arms"].items():
    xs = sorted(st)
    ls = "-" if a.startswith("9B") else "--"
    axes[0].plot(xs, [st[x]["recall"] for x in xs], ls, marker="o", label=a)
    axes[1].plot(xs, [st[x]["precision"] for x in xs], ls, marker="o", label=a)
    axes[2].plot(xs, [st[x]["boxes_per_crop"] for x in xs], ls, marker="o", label=a)
for ax, t in zip(axes, ["recall", "precision", "boxes per crop (GT = 6.0)"]):
    ax.set_title(t)
    ax.set_xlabel("SFT step")
axes[2].axhline(len(areas) / len(GT), color="grey", lw=0.8)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig-q1b-sft-dynamics.png", dpi=150)
