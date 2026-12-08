"""Audit analysis: greedy vs sampled support per nucleus on MoNuSeg val64 (384 GT). CPU only, read-only inputs."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
Q2A = Path("/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results")

def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0

def match(pred, gt, thr=0.5):
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    up, ug = set(), set()
    for v, i, j in pairs:
        if v <= thr: break
        if i not in up and j not in ug: up.add(i); ug.add(j)
    return ug

crops = [json.loads(l) for l in open(DATA / "validation.jsonl")]
GT = {}
for c in crops:
    m = np.array(Image.open(DATA / c["mask_path"]))
    trunc = set(c.get("truncated_instance_ids", []))
    items = []
    for gid in np.unique(m[m > 0]):
        yx = np.argwhere(m == gid)
        area = len(yx)
        box = [int(yx[:,1].min()), int(yx[:,0].min()), int(yx[:,1].max())+1, int(yx[:,0].max())+1]
        items.append({"gid": int(gid), "area": area, "box": box, "trunc": int(gid) in trunc,
                      "sliver": (int(gid) in trunc and area < 100)})
    # SFT target order: sorted by (top y, left x)
    order = sorted(range(len(items)), key=lambda i: (items[i]["box"][1], items[i]["box"][0]))
    for r, i in enumerate(order):
        items[i]["rank"] = r; items[i]["nrank"] = r / max(1, len(items)-1)
    GT[c["id"]] = items
NGT = sum(len(v) for v in GT.values())
print("GT", NGT, "slivers", sum(g["sliver"] for v in GT.values() for g in v),
      "truncated", sum(g["trunc"] for v in GT.values() for g in v), "crops", len(GT))

def greedy(path):
    """per crop: (set of gids hit by box proxy, set of gids hit by SAM mask IoU>0.5, n boxes)"""
    out = {}
    for l in open(path):
        r = json.loads(l)
        gts = GT[r["id"]]
        preds = [o["box"] for o in (r.get("converted_objects") or [])]
        hit = match(preds, [g["box"] for g in gts])
        box_g = {gts[j]["gid"] for j in hit}
        sam_g = set()
        for gid, iou in zip(r.get("raw_best_gt_ids") or [], r.get("raw_best_gt_ious") or []):
            if gid is not None and iou is not None and iou > 0.5: sam_g.add(int(gid))
        out[r["id"]] = (box_g, sam_g, len(preds), r.get("tp"), r.get("fp"))
    return out

def sampled(arm):
    out = {}
    for l in open(Q2A / arm / "tiles.jsonl"):
        t = json.loads(l)
        out[t["id"]] = dict(zip(t["gids"], t["hit_counts"])), t["samples"], t["objects"]
    return out

ARMS = {  # name: (greedy completions, q2a arm)
  "9B start H1@128": (RUNS/"g6x-9b448c128-pq/before/completions.jsonl", "s9-h1c128"),
  "9B GRPO-PQ G6x (433 st)": (RUNS/"g6x-9b448c128-pq/after/completions.jsonl", "g6x"),
  "9B GRPO-PQ+count G8x (357 st)": (RUNS/"g8x-9b448c128-pqcount/after/completions.jsonl", "g8x"),
  "9B cont-SFT C2x (800 st, lr1e-4)": (RUNS/"c2x-9b448c128-sftcont/after/completions.jsonl", "c2x"),
  "9B GRPO-obj 0.25 (300 st)": (RUNS/"q3a-obj025-9b448c128/after/completions.jsonl", "q3a-obj025"),
  "9B GRPO-obj 0.5 (300 st)": (RUNS/"q3a-obj050-9b448c128/after/completions.jsonl", "q3a-obj050"),
  "27B start H2@128": (RUNS/"g7-27b448c128-pq/before/completions.jsonl", "s27-h2c128"),
  "27B GRPO-PQ G7 (429 st)": (RUNS/"g7-27b448c128-pq/after/completions.jsonl", "g7"),
}
res = {}
for name, (gpath, arm) in ARMS.items():
    G = greedy(gpath); S = sampled(arm)
    k = None
    rows = []  # per nucleus: (count, greedy_box, greedy_sam, sliver, area, nrank, crop)
    for cid, gts in GT.items():
        counts, k, objs = S[cid]
        gb, gs, npred, _, _ = G[cid]
        for g in gts:
            rows.append((counts[g["gid"]], g["gid"] in gb, g["gid"] in gs, g["sliver"], g["area"], g["nrank"], cid))
    c = np.array([r[0] for r in rows]); gb = np.array([r[1] for r in rows]); gs = np.array([r[2] for r in rows])
    sl = np.array([r[3] for r in rows])
    union = c > 0
    d = {
      "k": k, "per_sample_recall": float(c.mean()/k), "union": int(union.sum()),
      "greedy_box_tp": int(gb.sum()), "greedy_sam_tp": int(gs.sum()),
      "greedy_box_in_union": int((gb & union).sum()), "greedy_box_outside_union": int((gb & ~union).sum()),
      "union_not_greedy_box": int((union & ~gb).sum()),
      "union_not_greedy_box_nosliver": int((union & ~gb & ~sl).sum()),
      "never": int((~union).sum()), "never_sliver": int((~union & sl).sum()),
      "greedy_boxes": int(sum(G[cid][2] for cid in GT)),
    }
    # P(greedy box hit | k bin)
    bins = [(0,0),(1,4),(5,8),(9,12),(13,15),(16,16)]
    d["p_greedy_given_k"] = {f"{a}-{b}": [int(((c>=a)&(c<=b)).sum()), float(gb[(c>=a)&(c<=b)].mean()) if ((c>=a)&(c<=b)).any() else None] for a,b in bins}
    # expected greedy recall if greedy were one sample: compare
    res[name] = d
    print(f"\n== {name}: k={k}")
    for kk, v in d.items():
        if kk != "p_greedy_given_k": print(f"   {kk}: {v}")
    print("   P(greedy box hit | hit count bin) [n, p]:", d["p_greedy_given_k"])

json.dump(res, open(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("waterfall.json"), "w"), indent=1)
