"""Zero-training probe: consensus decoding over the 16 logged T=1 samples per crop (box proxy, no SAM).
For each crop, boxes from all valid samples are clustered greedily (seed = box with most supporting samples,
members = boxes from other samples with IoU>0.5 to the seed, one per sample); the cluster's output box is the
coordinate-wise median; clusters supported by >= m samples are kept. Scored like support_eval (greedy one-to-one
box IoU > 0.5). Compared with the same policy's greedy answer, scored the same way."""
import json, re, sys
from pathlib import Path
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

crops = [json.loads(l) for l in open(DATA / "validation.jsonl")]
GT, SL = {}, {}
for c in crops:
    m = np.array(Image.open(DATA / c["mask_path"])); trunc = set(c.get("truncated_instance_ids", []))
    boxes, sl = [], []
    for gid in np.unique(m[m > 0]):
        yx = np.argwhere(m == gid)
        boxes.append([int(yx[:,1].min()), int(yx[:,0].min()), int(yx[:,1].max())+1, int(yx[:,0].max())+1])
        sl.append(int(gid) in trunc and len(yx) < 100)
    GT[c["id"]] = boxes; SL[c["id"]] = sl

def clusters(samples):
    items = [(s, b) for s, bs in enumerate(samples) for b in bs]
    alive = list(range(len(items))); out = []
    while alive:
        # support of each alive box = number of distinct other samples with an alive box IoU>0.5
        best, best_sup, best_mem = None, -1, None
        for i in alive:
            s, b = items[i]; mem = {s: i}
            for j in alive:
                sj, bj = items[j]
                if sj in mem: continue
                if iou(b, bj) > 0.5: mem[sj] = j
            if len(mem) > best_sup: best, best_sup, best_mem = i, len(mem), mem
        members = list(best_mem.values())
        box = np.median(np.array([items[j][1] for j in members]), axis=0).tolist()
        out.append((best_sup, box))
        alive = [i for i in alive if i not in set(members)]
    return out

ARMS = {"9B start": ("s9-h1c128", RUNS/"g6x-9b448c128-pq/before/completions.jsonl"),
        "9B GRPO-PQ G6x": ("g6x", RUNS/"g6x-9b448c128-pq/after/completions.jsonl"),
        "9B GRPO-PQ+count G8x": ("g8x", RUNS/"g8x-9b448c128-pqcount/after/completions.jsonl"),
        "9B cont-SFT C2x": ("c2x", RUNS/"c2x-9b448c128-sftcont/after/completions.jsonl"),
        "9B GRPO-obj0.25": ("q3a-obj025", RUNS/"q3a-obj025-9b448c128/after/completions.jsonl"),
        "27B start": ("s27-h2c128", RUNS/"g7-27b448c128-pq/before/completions.jsonl"),
        "27B GRPO-PQ G7": ("g7", RUNS/"g7-27b448c128-pq/after/completions.jsonl")}
NGT = sum(len(v) for v in GT.values())
res = {}
for name, (arm, gpath) in ARMS.items():
    CL = {}
    for l in open(Q2A / arm / "samples.jsonl"):
        r = json.loads(l)
        samples = [p for p in (parse(t) for t in r["texts"]) if p is not None]
        CL[r["id"]] = clusters(samples)
    greedy = {json.loads(l)["id"]: [o["box"] for o in (json.loads(l).get("converted_objects") or [])] for l in open(gpath)}
    gtp = sum(len(match(greedy[c], GT[c])) for c in GT); gpred = sum(len(greedy[c]) for c in GT)
    row = {"greedy": (gtp, gpred - gtp)}
    line = f"{name:22s} greedy TP/FP {gtp}/{gpred-gtp}  | vote m: "
    for mth in (1, 2, 3, 4, 5, 6, 8, 10, 12):
        tp = fp = 0
        for c in GT:
            keep = [b for s, b in CL[c] if s >= mth]
            h = match(keep, GT[c]); tp += len(h); fp += len(keep) - len(h)
        row[mth] = (tp, fp)
        line += f"{mth}:{tp}/{fp} "
    res[name] = row
    print(line)
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "vote.json", "w"), indent=1)
