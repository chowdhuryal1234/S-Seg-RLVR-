"""Audit: invalid-sample reasons, never-found rebinning, count calibration, raster-order recall, per-patient recall."""
import json, re, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
Q2A = Path("/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results")
ANS = re.compile(r"^\s*<answer>(.*)</answer>\s*$", re.S)

def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0.0

def match(pred, gt, thr=0.5):
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    up, ug, m = set(), set(), {}
    for v, i, j in pairs:
        if v <= thr: break
        if i not in up and j not in ug: up.add(i); ug.add(j); m[j] = i
    return ug, m

def parse(text, cap=8):
    mt = ANS.match(text or "")
    if not mt: return None, "no_answer_block_or_truncated"
    try: p = json.loads(mt.group(1))
    except Exception: return None, "bad_json"
    objs = p.get("objects") if isinstance(p, dict) else None
    if not isinstance(objs, list): return None, "no_objects"
    if len(objs) > cap: return None, f"over_cap"
    out = []
    for o in objs:
        try:
            b = o["box"]; pt = o["point"]
            x0, y0, x1, y1 = b; x, y = pt
        except Exception: return None, "bad_object"
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000): return None, "bad_box"
        if not (x0 <= x < x1 and y0 <= y < y1): return None, "point_outside_box"
        out.append([v * 0.128 for v in b])
    return out, None

crops = [json.loads(l) for l in open(DATA / "validation.jsonl")]
GT = {}; PAT = {}
for c in crops:
    m = np.array(Image.open(DATA / c["mask_path"]))
    trunc = set(c.get("truncated_instance_ids", []))
    items = []
    for gid in np.unique(m[m > 0]):
        yx = np.argwhere(m == gid)
        items.append({"gid": int(gid), "area": len(yx), "trunc": int(gid) in trunc,
                      "box": [int(yx[:,1].min()), int(yx[:,0].min()), int(yx[:,1].max())+1, int(yx[:,0].max())+1]})
    for it in items: it["sliver"] = it["trunc"] and it["area"] < 100
    order = sorted(range(len(items)), key=lambda i: (items[i]["box"][1], items[i]["box"][0]))
    for r, i in enumerate(order):
        items[i]["rank"] = r; items[i]["n"] = len(items)
    GT[c["id"]] = items; PAT[c["id"]] = c["patient_id"]

print("GT per crop distribution:", sorted(Counter(len(v) for v in GT.values()).items()))
print("crops with GT=8:", sum(len(v) == 8 for v in GT.values()), " GT in crops with 8:", sum(len(v) for v in GT.values() if len(v) == 8))

ARMS = ["s9-h1c128", "g6x", "g8x", "c2x", "q3a-obj025", "q3a-obj050", "s27-h2c128", "g7"]
summary = {}
for arm in ARMS:
    reasons = Counter(); nobj_valid = []; over8 = 0; total = 0
    bins = Counter(); never_total = 0
    for l in open(Q2A / arm / "samples.jsonl"):
        r = json.loads(l); gts = GT[r["id"]]; gboxes = [g["box"] for g in gts]
        best = np.zeros(len(gts)); hit = np.zeros(len(gts), bool); claimed = np.zeros(len(gts), bool)
        for t in r["texts"]:
            total += 1
            objs, err = parse(t)
            if err: reasons[err] += 1; continue
            nobj_valid.append(len(objs))
            ug, m = match(objs, gboxes)
            for j in ug: hit[j] = True
            for j, g in enumerate(gboxes):
                ious = [box_iou(p, g) for p in objs]
                if ious:
                    best[j] = max(best[j], max(ious))
                    if max(ious) > 0.5 and j not in ug: claimed[j] = True
        for j, g in enumerate(gts):
            if hit[j]: continue
            never_total += 1
            if g["sliver"]: bins["sliver(<100px,edge-cut)"] += 1
            elif best[j] > 0.5: bins["box_iou>0.5_but_lost_in_1to1_match"] += 1
            elif best[j] >= 0.1: bins["mislocated_or_misscaled_0.1-0.5"] += 1
            else: bins["no_box_at_all_<0.1"] += 1
    summary[arm] = {"samples": total, "invalid_reasons": dict(reasons), "mean_obj_valid": float(np.mean(nobj_valid)),
                    "never": never_total, "never_bins": dict(bins)}
    print(f"\n== {arm}: samples {total}, invalid {sum(reasons.values())} {dict(reasons)}; mean objects (valid) {np.mean(nobj_valid):.2f}")
    print("   never-found", never_total, "->", dict(bins))

# greedy: count calibration, raster order, per patient
def greedy(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        out[r["id"]] = [o["box"] for o in (r.get("converted_objects") or [])]
    return out
G_ARMS = {"9B start": RUNS/"g6x-9b448c128-pq/before/completions.jsonl",
          "G6x@300": RUNS/"g6x-9b448c128-pq/evaluations/step-300/completions.jsonl",
          "G8x@300": RUNS/"g8x-9b448c128-pqcount/evaluations/step-300/completions.jsonl",
          "C2x@300": RUNS/"c2x-9b448c128-sftcont/evaluations/step-300/completions.jsonl",
          "obj025@300": RUNS/"q3a-obj025-9b448c128/after/completions.jsonl",
          "27B start": RUNS/"g7-27b448c128-pq/before/completions.jsonl",
          "G7 final": RUNS/"g7-27b448c128-pq/after/completions.jsonl"}
for name, p in G_ARMS.items():
    G = greedy(p)
    gtn, prn = [], []
    rank_hits = defaultdict(list); pat = defaultdict(lambda: [0, 0])
    tail_hits = []; head_hits = []
    under = 0
    for cid, gts in GT.items():
        preds = G[cid]; gtn.append(len(gts)); prn.append(len(preds))
        ug, _ = match(preds, [g["box"] for g in gts])
        for j, g in enumerate(gts):
            if g["sliver"]: continue
            # normalized rank among all GT of the crop
            nr = g["rank"] / max(1, g["n"] - 1)
            rank_hits[min(3, int(nr * 4))].append(j in ug)
            pat[PAT[cid]][0] += (j in ug); pat[PAT[cid]][1] += 1
        if len(preds) < len(gts): under += 1
    gtn, prn = np.array(gtn), np.array(prn)
    slope = np.polyfit(gtn, prn, 1)
    print(f"\n== greedy {name}: boxes {prn.sum()} vs GT {gtn.sum()}; crops under-emitting {under}/64; fit pred = {slope[0]:.2f}*gt + {slope[1]:.2f}")
    print("   mean pred by GT count:", {int(k): round(float(prn[gtn == k].mean()), 2) for k in sorted(set(gtn))})
    print("   non-sliver recall by raster quartile (top->bottom):", {k: f"{np.mean(v):.2f} (n={len(v)})" for k, v in sorted(rank_hits.items())})
    print("   non-sliver recall by patient:", {k: f"{v[0]}/{v[1]}={v[0]/v[1]:.2f}" for k, v in sorted(pat.items())})
json.dump(summary, open(sys.argv[1] if len(sys.argv) > 1 else "format_audit.json", "w"), indent=1)
