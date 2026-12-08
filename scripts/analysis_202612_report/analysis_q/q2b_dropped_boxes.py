"""Q2b: are the boxes GRPO removes really wrong, or partly unlabelled nuclei? CPU only.

    /Users/conny/miniconda3/bin/python q2b_dropped_boxes.py  ->  q2b.json, fig-q2b-*.png

Pairs (same start checkpoint, same 64 validation crops, greedy):
  9B 448 px: start = H1 step 128; GRPO G6x (PQ reward), G8x (PQ + count); control C2x (continued SFT, lr 1e-4)
  27B 448 px: start = H2 step 128; GRPO G7 (PQ reward); no 27B control at 448 px
Box-level everything: a start box is "kept" if some final box in the same crop has box IoU > 0.5 with it, otherwise
"dropped"; a final box with no start partner is "new". TP/FP = Hungarian match to GT tight boxes at IoU > 0.5.
For each FP box: share of its area on labelled nuclei ("off-label" if < 10%), hematoxylin stain (median optical
density of the darker half of the box), and distance to the edge of the 1000 px source image.
An off-label FP that is as dark as labelled nuclei is a *candidate* unlabelled nucleus; this is a proxy, not a
pathologist's judgement.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
R = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
HED_INV = np.linalg.inv(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))
PAIRS = {
    "9B GRPO-PQ (G6x)": (R / "g6x-9b448c128-pq/before", R / "g6x-9b448c128-pq/after"),
    "9B GRPO-PQ+count (G8x)": (R / "g8x-9b448c128-pqcount/before", R / "g8x-9b448c128-pqcount/after"),
    "9B continued SFT (C2x)": (R / "c2x-9b448c128-sftcont/before", R / "c2x-9b448c128-sftcont/after"),
    "27B GRPO-PQ (G7)": (R / "g7-27b448c128-pq/before", R / "g7-27b448c128-pq/after"),
}


def hem(rgb):
    od = -np.log(np.maximum(rgb.astype(np.float64), 1.0) / 255.0)
    return (od.reshape(-1, 3) @ HED_INV)[:, 0].reshape(rgb.shape[:2])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def hungarian(A, B):
    if not A or not B:
        return {}
    M = np.array([[iou(a, b) for b in B] for a in A])
    r, c = linear_sum_assignment(-M)
    return {i: j for i, j in zip(r, c) if M[i, j] > 0.5}


crops = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "validation.jsonl")}
CROP = {}
for cid, c in crops.items():
    m = np.array(Image.open(DATA / c["mask_path"]))
    img = np.array(Image.open(DATA / c["image_path"]).convert("RGB"))
    gts = []
    for iid in c["instance_ids"]:
        ys, xs = np.nonzero(m == iid)
        if len(xs):
            gts.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    CROP[cid] = {"mask": m, "img": img, "H": hem(img), "gts": gts, "bbox": c["bbox_xyxy"]}
labelled_hem = np.concatenate([v["H"][v["mask"] > 0] for v in CROP.values()])
REF = {"labelled_px_median": float(np.median(labelled_hem)),
       "background_px_median": float(np.median(np.concatenate([v["H"][v["mask"] == 0] for v in CROP.values()])))}


def boxes(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        out[r["id"]] = [tuple(o["box"]) for o in (r.get("converted_objects") or []) if o["box"][2] > o["box"][0] and o["box"][3] > o["box"][1]]
    return out


def describe(cid, b):
    v = CROP[cid]
    x0, y0, x1, y1 = [int(round(t)) for t in b]
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(max(x1, x0 + 1), 128), min(max(y1, y0 + 1), 128)
    patch = v["H"][y0:y1, x0:x1].ravel()
    dark = float(np.median(patch[patch >= np.median(patch)])) if patch.size else 0.0
    on = float((v["mask"][y0:y1, x0:x1] > 0).mean()) if patch.size else 0.0
    bx0, by0 = v["bbox"][0], v["bbox"][1]
    edge = min(bx0 + x0, by0 + y0, 1000 - (bx0 + x1), 1000 - (by0 + y1))
    return {"crop": cid, "box": [x0, y0, x1, y1], "stain": round(dark, 3), "on_label": round(on, 3), "src_edge_px": int(edge)}


# stain of TP boxes in the start outputs = reference for "looks like a real nucleus"
results, gallery = {"reference": REF}, {}
for name, (b_path, a_path) in PAIRS.items():
    B, A = boxes(b_path / "completions.jsonl"), boxes(a_path / "completions.jsonl")
    cats = {k: [] for k in ["start_TP", "start_FP", "dropped_TP", "dropped_FP", "kept_FP", "new_TP", "new_FP"]}
    for cid in CROP:
        b, a, g = B.get(cid, []), A.get(cid, []), CROP[cid]["gts"]
        tp_b, tp_a = set(hungarian(b, g)), set(hungarian(a, g))
        ba = hungarian(b, a)
        kept_a = set(ba.values())
        for i, bx in enumerate(b):
            d = describe(cid, bx)
            cats["start_TP" if i in tp_b else "start_FP"].append(d)
            if i not in ba:
                cats["dropped_TP" if i in tp_b else "dropped_FP"].append(d)
            elif i not in tp_b:
                cats["kept_FP"].append(d)
        for j, ax_ in enumerate(a):
            if j not in kept_a:
                cats["new_TP" if j in tp_a else "new_FP"].append(describe(cid, ax_))

    def summ(L):
        if not L:
            return {"n": 0}
        s = np.array([x["stain"] for x in L])
        off = [x for x in L if x["on_label"] < 0.1]
        return {"n": len(L), "stain_median": round(float(np.median(s)), 3), "off_label_n": len(off),
                "off_label_dark_n": sum(x["stain"] >= REF["labelled_px_median"] for x in off),
                "near_src_edge_n": sum(x["src_edge_px"] < 32 for x in L)}
    results[name] = {k: summ(v) for k, v in cats.items()}
    gallery[name] = sorted([x for x in cats["dropped_FP"] if x["on_label"] < 0.1], key=lambda x: -x["stain"])
(HERE / "q2b.json").write_text(json.dumps({"summary": results, "dropped_off_label": gallery}, indent=1))

print("reference stain: labelled-nucleus pixels median", round(REF["labelled_px_median"], 3),
      "| background", round(REF["background_px_median"], 3))
for name, r in results.items():
    if name == "reference":
        continue
    print(f"\n{name}")
    for k, v in r.items():
        print(f"  {k:11s} {v}")


def draw_gallery(name, items, fname, n=24):
    items = items[:n]
    if not items:
        return
    cols = 6
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    for ax in np.ravel(axes):
        ax.axis("off")
    for k, (ax, it) in enumerate(zip(np.ravel(axes), items)):
        v = CROP[it["crop"]]
        ax.imshow(v["img"])
        ax.contour(v["mask"] > 0, levels=[0.5], colors="lime", linewidths=0.6)
        x0, y0, x1, y1 = it["box"]
        ax.add_patch(mpatches.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.4))
        ax.set_title(f"#{k + 1} stain {it['stain']:.2f}\nedge {it['src_edge_px']}px", fontsize=7)
    fig.suptitle(f"{name}: start boxes on no labelled nucleus that training removed (red); green = GT outlines", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / fname, dpi=140)


draw_gallery("9B GRPO-PQ (G6x)", gallery["9B GRPO-PQ (G6x)"], "fig-q2b-gallery-g6x.png")
draw_gallery("9B continued SFT (C2x)", gallery["9B continued SFT (C2x)"], "fig-q2b-gallery-c2x.png")
draw_gallery("27B GRPO-PQ (G7)", gallery["27B GRPO-PQ (G7)"], "fig-q2b-gallery-g7.png")
