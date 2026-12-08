"""Q2b re-check at a matched step (300) instead of each run's final adapter: which start boxes are dropped / new boxes added.
Box level: start box 'kept' if a later box in the same crop has box IoU>0.5 with it; later box 'new' otherwise.
TP/FP: greedy one-to-one box IoU>0.5 vs GT boxes (support_eval rule)."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
R = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0
def match(pred, gt, thr=0.5):
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    up, ug = set(), set()
    for v, i, j in pairs:
        if v <= thr: break
        if i not in up and j not in ug: up.add(i); ug.add(j)
    return up
GT = {}
for l in open(DATA / "validation.jsonl"):
    c = json.loads(l); m = np.array(Image.open(DATA / c["mask_path"]))
    GT[c["id"]] = [[int(yx[:,1].min()), int(yx[:,0].min()), int(yx[:,1].max())+1, int(yx[:,0].max())+1]
                   for gid in np.unique(m[m > 0]) for yx in [np.argwhere(m == gid)]]
def load(p):
    return {json.loads(l)["id"]: [o["box"] for o in (json.loads(l).get("converted_objects") or [])] for l in open(p)}
start = load(R / "g6x-9b448c128-pq/before/completions.jsonl")
arms = {"G6x@300 (PQ)": R/"g6x-9b448c128-pq/evaluations/step-300/completions.jsonl",
        "G8x@300 (PQ+count)": R/"g8x-9b448c128-pqcount/evaluations/step-300/completions.jsonl",
        "obj0.25@300": R/"q3a-obj025-9b448c128/after/completions.jsonl",
        "obj0.5@300": R/"q3a-obj050-9b448c128/after/completions.jsonl",
        "C2x@300 (cont SFT lr1e-4)": R/"c2x-9b448c128-sftcont/evaluations/step-300/completions.jsonl",
        "C2x@150": R/"c2x-9b448c128-sftcont/evaluations/step-150/completions.jsonl",
        "G6x@433 final": R/"g6x-9b448c128-pq/after/completions.jsonl",
        "C2x@800 final": R/"c2x-9b448c128-sftcont/after/completions.jsonl"}
for name, p in arms.items():
    after = load(p)
    st = dict(start_tp=0, start_fp=0, dropped_tp=0, dropped_fp=0, new_tp=0, new_fp=0, after_tp=0, after_fp=0)
    for c, gts in GT.items():
        S, A = start[c], after[c]
        stp = match(S, gts); atp = match(A, gts)
        for i, b in enumerate(S):
            kept = any(iou(b, a) > 0.5 for a in A)
            st["start_tp" if i in stp else "start_fp"] += 1
            if not kept: st["dropped_tp" if i in stp else "dropped_fp"] += 1
        for j, a in enumerate(A):
            st["after_tp" if j in atp else "after_fp"] += 1
            if not any(iou(a, b) > 0.5 for b in S): st["new_tp" if j in atp else "new_fp"] += 1
    print(f"{name:26s} start {st['start_tp']}/{st['start_fp']} -> after {st['after_tp']}/{st['after_fp']} | dropped TP {st['dropped_tp']} FP {st['dropped_fp']} | new TP {st['new_tp']} FP {st['new_fp']}")
