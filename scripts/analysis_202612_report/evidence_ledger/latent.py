"""Where are 'latent' nuclei (hit by >=1 of 16 samples, missed by greedy)? Under-emitting crops? Late in raster order?"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
Q2A = Path("/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results")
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
    return ug, up
GT = {}
for l in open(DATA / "validation.jsonl"):
    c = json.loads(l); m = np.array(Image.open(DATA / c["mask_path"])); trunc = set(c.get("truncated_instance_ids", []))
    items = []
    for gid in np.unique(m[m > 0]):
        yx = np.argwhere(m == gid)
        items.append({"gid": int(gid), "box": [int(yx[:,1].min()), int(yx[:,0].min()), int(yx[:,1].max())+1, int(yx[:,0].max())+1],
                      "sliver": int(gid) in trunc and len(yx) < 100, "area": len(yx)})
    order = sorted(range(len(items)), key=lambda i: (items[i]["box"][1], items[i]["box"][0]))
    for r, i in enumerate(order): items[i]["rank"] = r
    GT[c["id"]] = items
for name, arm, gp in [("9B start", "s9-h1c128", RUNS/"g6x-9b448c128-pq/before/completions.jsonl"),
                      ("27B start", "s27-h2c128", RUNS/"g7-27b448c128-pq/before/completions.jsonl")]:
    S = {}
    for l in open(Q2A / arm / "tiles.jsonl"):
        t = json.loads(l); S[t["id"]] = dict(zip(t["gids"], t["hit_counts"]))
    G = {json.loads(l)["id"]: [o["box"] for o in (json.loads(l).get("converted_objects") or [])] for l in open(gp)}
    lat_under = lat_full = 0; lat_after_last_hit = lat_before = 0; lat_area = []; found_area = []
    fp_in_latent_crops = 0; latent_crops = set()
    for cid, gts in GT.items():
        preds = G[cid]; ug, up = match(preds, [g["box"] for g in gts])
        under = len(preds) < len(gts)
        found_ranks = [gts[j]["rank"] for j in ug]
        for j, g in enumerate(gts):
            if g["sliver"]: continue
            if S[cid][g["gid"]] > 0 and j not in ug:
                latent_crops.add(cid)
                if under: lat_under += 1
                else: lat_full += 1
                if found_ranks and g["rank"] > max(found_ranks): lat_after_last_hit += 1
                else: lat_before += 1
                lat_area.append(g["area"])
            elif j in ug: found_area.append(g["area"])
        if cid in latent_crops: fp_in_latent_crops += len(preds) - len(up)
    n = lat_under + lat_full
    print(f"{name}: non-sliver latent nuclei {n}; in crops where greedy wrote fewer boxes than GT: {lat_under} ({lat_under/n:.0%}); "
          f"in crops with >= GT boxes: {lat_full}; ranked after the last greedy-found nucleus: {lat_after_last_hit} ({lat_after_last_hit/n:.0%}); "
          f"median area latent {np.median(lat_area):.0f} px vs found {np.median(found_area):.0f} px; greedy FPs in latent crops {fp_in_latent_crops}")
