"""Waterfall per arm, split sliver / non-sliver: pointed-at (best IoU>=0.1 in any of 16 samples), union@16 (IoU>0.5,
one-to-one), greedy (box proxy), per-sample mean. Also per patient. MoNuSeg val64, 384 GT."""
import json, re
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
Q2A = Path("/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results")
ANS = re.compile(r"^\s*<answer>(.*)</answer>\s*$", re.S)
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
    return ug
def parse(text):
    mt = ANS.match(text or "")
    if not mt: return None
    try:
        objs = json.loads(mt.group(1))["objects"]
        if not isinstance(objs, list) or len(objs) > 8: return None
        out = []
        for o in objs:
            x0, y0, x1, y1 = o["box"]; x, y = o["point"]
            if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 and x0 <= x < x1 and y0 <= y < y1): return None
            out.append([v * 0.128 for v in (x0, y0, x1, y1)])
        return out
    except Exception:
        return None
GT, SL, PAT = {}, {}, {}
for l in open(DATA / "validation.jsonl"):
    c = json.loads(l); m = np.array(Image.open(DATA / c["mask_path"])); trunc = set(c.get("truncated_instance_ids", []))
    bx, sl = [], []
    for gid in np.unique(m[m > 0]):
        yx = np.argwhere(m == gid)
        bx.append([int(yx[:,1].min()), int(yx[:,0].min()), int(yx[:,1].max())+1, int(yx[:,0].max())+1]); sl.append(int(gid) in trunc and len(yx) < 100)
    GT[c["id"]] = bx; SL[c["id"]] = sl; PAT[c["id"]] = c["patient_id"]
ARMS = {"9B start": ("s9-h1c128", RUNS/"g6x-9b448c128-pq/before/completions.jsonl"),
        "9B G6x PQ": ("g6x", RUNS/"g6x-9b448c128-pq/after/completions.jsonl"),
        "9B G8x PQ+count": ("g8x", RUNS/"g8x-9b448c128-pqcount/after/completions.jsonl"),
        "9B C2x cont-SFT": ("c2x", RUNS/"c2x-9b448c128-sftcont/after/completions.jsonl"),
        "9B obj0.25": ("q3a-obj025", RUNS/"q3a-obj025-9b448c128/after/completions.jsonl"),
        "27B start": ("s27-h2c128", RUNS/"g7-27b448c128-pq/before/completions.jsonl"),
        "27B G7 PQ": ("g7", RUNS/"g7-27b448c128-pq/after/completions.jsonl")}
for name, (arm, gp) in ARMS.items():
    greedy = {json.loads(l)["id"]: [o["box"] for o in (json.loads(l).get("converted_objects") or [])] for l in open(gp)}
    agg = defaultdict(lambda: np.zeros(5))  # key -> [n, pointed, union, greedy, persample_sum]
    for l in open(Q2A / arm / "samples.jsonl"):
        r = json.loads(l); cid = r["id"]; gts = GT[cid]
        samples = [parse(t) for t in r["texts"]]
        k = len(samples)
        hits = np.zeros(len(gts)); best = np.zeros(len(gts))
        for s in samples:
            if s is None: continue
            for j in match(s, gts): hits[j] += 1
            for j, g in enumerate(gts):
                if s: best[j] = max(best[j], max(iou(p, g) for p in s))
        gh = match(greedy[cid], gts)
        for j in range(len(gts)):
            for key in ("ALL", "sliver" if SL[cid][j] else "non-sliver", "pat:" + PAT[cid][5:] + ("" if not SL[cid][j] else "-sl")):
                agg[key] += [1, best[j] >= 0.1, hits[j] > 0, j in gh, hits[j] / k]
    print(f"\n== {name}")
    for key in ["ALL", "non-sliver", "sliver"] + sorted(k for k in agg if k.startswith("pat:") and not k.endswith("-sl")):
        n, p, u, g, s = agg[key]
        print(f"   {key:18s} n={int(n):3d} pointed(IoU>=.1)@16 {p/n:.3f} ({int(p)})  union@16 {u/n:.3f} ({int(u)})  greedy {g/n:.3f} ({int(g)})  per-sample {s/n:.3f}")
