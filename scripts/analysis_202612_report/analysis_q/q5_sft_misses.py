"""Q5 (read-only): what are the nuclei that continued SFT still cannot find?

    /Users/conny/miniconda3/bin/python q5_sft_misses.py  ->  q5-sft-misses/{summary.json, nuclei.csv, sheet_*.png}

Inputs: support_eval outputs (k = 16 samples at T = 1) on the 64 MoNuSeg validation crops (384 GT), same as q3a_support.py.
Hit = predicted box IoU > 0.5 with the GT box (no SAM). Groups, by hit count over the 16 samples:
  stuck    : never hit by the 9B start (s9-h1c128) and never hit after continued SFT (c2x)   [expected 48]
  rescued  : never hit by the start, hit at least once after c2x                            [expected 33]
  found    : hit at least once by the start
Per nucleus: area, sliver (truncated at the tile edge and < 100 px, as in the tiles files), edge, contrast (darkness inside
vs a 3 px ring outside), touching another GT nucleus, crop GT count, and the best box IoU any of the 16 c2x / start samples
reached (near miss vs nothing nearby).
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/conny/Desktop/RLVR/support-worktree-20261119/scripts")
sys.path.insert(0, "/Users/conny/Desktop/RLVR/support-worktree-20261119")
from nucleus_rl.rewards import parse_completion  # noqa: E402  (the parser support_eval used)
from support_eval import match  # noqa: E402  (the hit definition the tiles files used)

HERE = Path(__file__).resolve().parent
RES = HERE / "q2a-results"
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
OUT = HERE / "q5-sft-misses"
OUT.mkdir(exist_ok=True)
START, SFT = "s9-h1c128", "c2x"
FONT = ImageFont.load_default()

MAN = {r["id"]: r for r in map(json.loads, (DATA / "validation.jsonl").read_text().splitlines())}
TILES = {a: {t["id"]: t for t in map(json.loads, open(RES / a / "tiles.jsonl"))} for a in (START, SFT)}
SAMPLES = {a: {s["id"]: s for s in map(json.loads, open(RES / a / "samples.jsonl"))} for a in (START, SFT)}
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)


def boxes_of(text, size):
    """Boxes (pixel xyxy) of one answer as support_eval reads it (normalized1000 frame, cap 8); [] if invalid."""
    parsed = parse_completion(text, width=1000, height=1000, max_objects=8)
    return [[v * size / 1000 for v in o.box] for o in parsed.objects] if parsed.valid else []


def biou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dilate(m, r):
    out = m.copy()
    for _ in range(r):
        p = np.pad(out, 1)
        out = out | p[2:, 1:-1] | p[:-2, 1:-1] | p[1:-1, 2:] | p[1:-1, :-2]
    return out


def outline(m):
    p = np.pad(m, 1)
    return m & ~(p[2:, 1:-1] & p[:-2, 1:-1] & p[1:-1, 2:] & p[1:-1, :-2])


rows, crops = [], {}
recount_ok = True
for cid, rec in sorted(MAN.items()):
    img = np.asarray(Image.open(DATA / rec["image_path"]).convert("RGB"))
    lab = np.asarray(Image.open(DATA / rec["mask_path"])).astype(np.int64)
    size = lab.shape[0]
    dark = 255.0 - img.mean(axis=2)
    t_start, t_sft = TILES[START][cid], TILES[SFT][cid]
    assert t_start["gids"] == t_sft["gids"] == [int(g) for g in np.unique(lab[lab > 0])], cid
    preds = {a: [boxes_of(t, size) for t in SAMPLES[a][cid]["texts"]] for a in (START, SFT)}
    crops[cid] = (img, lab, preds)
    trunc = set(rec.get("truncated_instance_ids", []))
    gt_boxes = []
    for gid in t_sft["gids"]:
        yx = np.argwhere(lab == gid)
        gt_boxes.append([yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max() + 1, yx[:, 0].max() + 1])
    matched = {a: [match(bs, gt_boxes) for bs in preds[a]] for a in (START, SFT)}
    for j, gid in enumerate(t_sft["gids"]):
        m = lab == gid
        yx = np.argwhere(m)
        gb = [yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max() + 1, yx[:, 0].max() + 1]
        best, hits = {}, {}
        for a in (START, SFT):
            ious = [max([biou(b, gb) for b in bs] or [0.0]) for bs in preds[a]]
            best[a], hits[a] = max(ious), sum(j in mt for mt in matched[a])
        recount_ok &= hits[START] == t_start["hit_counts"][j] and hits[SFT] == t_sft["hit_counts"][j]
        ring = dilate(m, 3) & ~dilate(m, 0) & (lab == 0)
        others = (lab > 0) & ~m
        group = "found" if t_start["hit_counts"][j] else ("rescued" if t_sft["hit_counts"][j] else "stuck")
        rows.append(dict(id=cid, gid=int(gid), group=group, area=int(m.sum()),
                         sliver=int(gid) in t_sft["slivers"], edge=int(gid) in trunc,
                         contrast=float(dark[m].mean() - dark[ring].mean()) if ring.any() else float("nan"),
                         touching=bool((dilate(m, 1) & others).any()), n_gt=len(t_sft["gids"]),
                         best_iou_start=round(best[START], 3), best_iou_sft=round(best[SFT], 3),
                         hits_start=hits[START], hits_sft=hits[SFT],
                         boxes_per_sample_sft=round(float(np.mean(t_sft["objects"])), 2)))

assert recount_ok, "recomputed hit counts differ from tiles.jsonl"
with open(OUT / "nuclei.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def summarize(sel):
    a = np.array([r["area"] for r in sel])
    c = np.array([r["contrast"] for r in sel if r["contrast"] == r["contrast"]])
    b = np.array([r["best_iou_sft"] for r in sel])
    return {"n": len(sel), "sliver": sum(r["sliver"] for r in sel), "edge": sum(r["edge"] for r in sel),
            "area_median": float(np.median(a)), "area_lt100": int((a < 100).sum()),
            "contrast_median": float(np.median(c)), "touching": sum(r["touching"] for r in sel),
            "n_gt_mean": float(np.mean([r["n_gt"] for r in sel])),
            "sft_best_iou": {"none_<0.1": int((b < 0.1).sum()), "0.1-0.3": int(((b >= 0.1) & (b < 0.3)).sum()),
                             "near_0.3-0.5": int(((b >= 0.3) & (b <= 0.5)).sum())},
            "boxes_per_sample_minus_n_gt": float(np.mean([r["boxes_per_sample_sft"] - r["n_gt"] for r in sel]))}


summary = {g: summarize([r for r in rows if r["group"] == g]) for g in ("stuck", "rescued", "found")}
summary["recount_matches_tiles"] = recount_ok
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def panel(r):
    img, lab, preds = crops[r["id"]]
    S, H = 3, lab.shape[0]
    big = np.kron(img, np.ones((S, S, 1), np.uint8)).copy()
    for g in np.unique(lab[lab > 0]):
        e = np.kron(outline(lab == g), np.ones((S, S), bool))
        if g == r["gid"]:
            big[e | np.roll(e, 1, 0) | np.roll(e, 1, 1)] = [255, 230, 0]
        else:
            big[e] = [0, 200, 0]
    pi = Image.fromarray(big)
    d = ImageDraw.Draw(pi)
    yx = np.argwhere(lab == r["gid"])
    gb = [yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max() + 1, yx[:, 0].max() + 1]
    near = sorted((biou(b, gb), b) for bs in preds[SFT] for b in bs)
    for _, b in near[-6:]:  # the c2x boxes closest to the target, so the sheet stays readable
        if _ > 0:
            d.rectangle([b[0] * S, b[1] * S, b[2] * S, b[3] * S], outline=(0, 220, 255), width=1)
    cy, cx = yx.mean(0).astype(int)
    rad = 20
    y0, x0, y1, x1 = max(0, cy - rad), max(0, cx - rad), min(H, cy + rad), min(H, cx + rad)
    z = Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * 8, (y1 - y0) * 8), Image.NEAREST)
    zz = Image.new("RGB", (rad * 16, rad * 16), (40, 40, 40))
    zz.paste(z, (0, 0))
    zd = ImageDraw.Draw(zz)
    tx, ty = (cx - x0) * 8, (cy - y0) * 8
    zd.line([tx, 0, tx, 14], fill=(255, 230, 0), width=3)
    zd.line([0, ty, 14, ty], fill=(255, 230, 0), width=3)
    canvas = Image.new("RGB", (pi.width + pi.height + 10, pi.height + 30), (255, 255, 255))
    canvas.paste(pi, (0, 30))
    canvas.paste(zz.resize((pi.height, pi.height)), (pi.width + 10, 30))
    tag = ("sliver " if r["sliver"] else "edge " if r["edge"] else "") + ("touching " if r["touching"] else "")
    t1 = f"{r['group'][0].upper()}{r['k']} {r['id'][:23]} g{r['gid']}  area {r['area']}  {tag}"
    t2 = f"contrast {r['contrast']:.0f}  best box IoU: start {r['best_iou_start']:.2f} / SFT {r['best_iou_sft']:.2f}  nGT {r['n_gt']}"
    dd = ImageDraw.Draw(canvas)
    dd.text((2, 2), t1, fill=(0, 0, 0), font=FONT)
    dd.text((2, 15), t2, fill=(0, 0, 0), font=FONT)
    return canvas


def sheets(name, sel, per=8, cols=2):
    for k in range(0, len(sel), per):
        chunk = [panel(r) for r in sel[k:k + per]]
        w, h = chunk[0].size
        n_rows = (len(chunk) + cols - 1) // cols
        sh = Image.new("RGB", (cols * (w + 12), n_rows * (h + 12)), (255, 255, 255))
        for i, p in enumerate(chunk):
            sh.paste(p, ((i % cols) * (w + 12), (i // cols) * (h + 12)))
        sh.save(OUT / f"{name}_{k // per + 1:02d}.png")


stuck = sorted([r for r in rows if r["group"] == "stuck"], key=lambda r: (r["sliver"], r["edge"], -r["area"]))
for k, r in enumerate(stuck, 1):
    r["k"] = k
sheets("sheet_stuck", stuck)
print(json.dumps(summary, indent=1))
