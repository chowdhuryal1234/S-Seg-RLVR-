"""Q3a follow-up: does the per-object (obj) reward keep the set of findable nuclei that PQ-reward GRPO shrinks?

    /Users/conny/miniconda3/bin/python q3a_support.py [RESULTS_DIR]  ->  q3a-support.json

Same inputs and hit definition as q2a_hit_rates.py: support_eval.py outputs with k = 16 samples at T = 1 per crop
on the 64 MoNuSeg validation crops (384 GT). Hit = predicted box IoU > 0.5 with the GT box (no SAM).

The prediction written before the run (RESEARCH-PLAN.md, Q3a (1)) is that both obj arms keep union@16 at or above
the start's 0.789.
Every comparison is paired on the same crops. CIs come from 2000 crop bootstraps (seed 0).

Caveat: the reference arms' final adapters ran different lengths. G6x ran 433 GRPO steps, G8x 357 and C2x 800 SFT
steps, while the obj arms ran 300 steps.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "q2a-results"
LABEL = {"s9-h1c128": "9B start (H1@128)", "g6x": "GRPO-PQ (G6x)", "g8x": "GRPO-PQ+count (G8x)",
         "c2x": "continued SFT (C2x)", "q3a-obj025": "GRPO-obj lambda=0.25", "q3a-obj050": "GRPO-obj lambda=0.5"}
COMPARE = [(a, b) for a in ("q3a-obj025", "q3a-obj050") for b in ("s9-h1c128", "g6x", "g8x", "c2x")]
COMPARE += [("q3a-obj025", "q3a-obj050")]
BINS = ["never", "rare", "sometimes", "often", "always"]


def tiles(arm):
    return {t["id"]: t for t in map(json.loads, open(ROOT / arm / "tiles.jsonl"))}


T = {a: tiles(a) for a in LABEL}
ids = sorted(set.intersection(*(set(t) for t in T.values())))
assert all(len(t) == len(ids) for t in T.values()), "arms cover different crops"
for a in LABEL:  # same nuclei, same order, in every arm
    for i in ids:
        assert T[a][i]["gids"] == T["s9-h1c128"][i]["gids"], (a, i)
K = {T[a][ids[0]]["samples"] for a in LABEL}
assert K == {16}, K
k = 16


def crop_vec(arm):
    """Per crop: GT count, non-sliver GT, summed hits, union hits, non-sliver union hits, boxes written, valid samples."""
    rows = []
    for i in ids:
        t = T[arm][i]
        c = np.array(t["hit_counts"])
        ns = np.array([g not in t["slivers"] for g in t["gids"]])
        rows.append((len(c), ns.sum(), c.sum(), (c > 0).sum(), ((c > 0) & ns).sum(), sum(t["objects"]),
                     t["samples"] - t["invalid"]))
    return np.array(rows, dtype=float)


V = {a: crop_vec(a) for a in LABEL}


def metrics(X, sel):
    s = X[sel].sum(0)
    return {"per_sample_recall": s[2] / (s[0] * k), "union_recall": s[3] / s[0], "union_no_sliver": s[4] / s[1],
            "never_hit": 1 - s[3] / s[0], "boxes_per_sample": s[5] / (len(sel) * k),
            "per_valid_sample_recall": s[2] / (X[sel][:, 0] * X[sel][:, 6]).sum()}


allsel = np.arange(len(ids))
levels = {a: metrics(V[a], allsel) for a in LABEL}
for a in LABEL:
    levels[a]["invalid_samples"] = int(sum(T[a][i]["invalid"] for i in ids))

rng = np.random.default_rng(0)
boot = [rng.integers(0, len(ids), len(ids)) for _ in range(2000)]
pairs = {}
for a, b in COMPARE:
    point = {m: levels[a][m] - levels[b][m] for m in levels[a] if m != "invalid_samples"}
    draws = [{m: metrics(V[a], s)[m] - metrics(V[b], s)[m] for m in point} for s in boot]
    ci = {m: [float(np.percentile([d[m] for d in draws], q)) for q in (2.5, 97.5)] for m in point}
    lost = gained = 0
    for i in ids:
        for ca, cb in zip(T[a][i]["hit_counts"], T[b][i]["hit_counts"]):
            lost += cb > 0 and ca == 0
            gained += cb == 0 and ca > 0
    pairs[f"{a} - {b}"] = {"delta": point, "ci95": ci, "nuclei_lost": int(lost), "nuclei_gained": int(gained)}


def bin_of(c):
    return 0 if c == 0 else 4 if c == k else 1 if c <= k // 4 else 2 if c <= k // 2 else 3


trans = {}
for a in ("g6x", "g8x", "c2x", "q3a-obj025", "q3a-obj050"):
    by = {b: [] for b in BINS}
    never_found = never_total = 0
    for i in ids:
        for cs, ca in zip(T["s9-h1c128"][i]["hit_counts"], T[a][i]["hit_counts"]):
            by[BINS[bin_of(cs)]].append((ca - cs) / k)
            if cs == 0:
                never_total += 1
                never_found += ca > 0
    trans[a] = {"mean_hit_rate_change_by_start_bin": {b: [float(np.mean(v)) if v else None, len(v)] for b, v in by.items()},
                "never_at_start": never_total, "never_at_start_found_after": int(never_found)}

out = {"crops": len(ids), "gt": int(V["s9-h1c128"][:, 0].sum()), "k": k, "levels": levels, "pairs": pairs,
       "transitions_vs_start": trans,
       "prediction_1_union_at_least_start": {a: bool(levels[a]["union_recall"] >= levels["s9-h1c128"]["union_recall"])
                                             for a in ("q3a-obj025", "q3a-obj050")}}
(HERE / "q3a-support.json").write_text(json.dumps(out, indent=1))

print(f"{len(ids)} crops, {out['gt']} GT nuclei, k = {k}")
print(f"{'arm':24s} per-sample  union@16  union-no-sliver  never  boxes/sample  invalid")
for a, r in levels.items():
    print(f"{LABEL[a]:24s} {r['per_sample_recall']:.3f}      {r['union_recall']:.3f}     {r['union_no_sliver']:.3f}"
          f"            {r['never_hit']:.3f}  {r['boxes_per_sample']:.2f}          {r['invalid_samples']}")
print()
for name, p in pairs.items():
    a, b = name.split(" - ")
    print(f"{LABEL[a]} - {LABEL[b]}: nuclei lost {p['nuclei_lost']}, gained {p['nuclei_gained']}")
    for m in ("per_sample_recall", "union_recall", "union_no_sliver", "boxes_per_sample"):
        lo, hi = p["ci95"][m]
        print(f"   d {m:18s} {p['delta'][m]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
print()
for a, t in trans.items():
    ch = t["mean_hit_rate_change_by_start_bin"]
    print(f"{LABEL[a]:24s} never-at-start found after: {t['never_at_start_found_after']}/{t['never_at_start']};  "
          + "  ".join(f"{b} {v[0]:+.2f}" for b, v in ch.items() if v[0] is not None))
print("\nprediction (1) union >= start:", out["prediction_1_union_at_least_start"])
