"""Is GRPO's gain over its SFT start just a learned confidence threshold? Box voting over k = 16 samples vs greedy.

    /Users/conny/miniconda3/envs/bst261/bin/python -I voting_threshold.py   ->  results.json

CPU only. Reads existing outputs; writes only into this folder. (The base miniconda python has no PIL/matplotlib;
the bst261 env has numpy, PIL, matplotlib.)

Inputs (read only)
  - 64 MoNuSeg validation crops / 384 GT: S-Seg-RLVR-/data/monuseg_official30_grpo_v1/validation.jsonl + masks.
  - k = 16 samples at T = 1 per crop and arm: local-notes/paper-1119/analysis/q2a-results/<arm>/samples.jsonl
    (support_eval.py, commit 0f3ce28; each GRPO/control arm = its FINAL adapter).
  - Greedy outputs: S-Seg-RLVR-/runs/grpo_20261020/<run>/{before,after,evaluations/step-N}/completions.jsonl.
    before/ = merged SFT start (the same policy the 16-sample start arm samples from); after/ = final adapter
    (the same weights as the 16-sample arm).

Definitions (box proxy, no SAM)
  - GT boxes, parser, coordinate conversion and matching are copied verbatim from scripts/support_eval.py and
    nucleus_rl/rewards.py (commit 0f3ce28; identical in tooling-worktree-20261113). Step 1 re-derives every
    tiles.jsonl hit count from samples.jsonl to prove it.
  - Match = greedy one-to-one, highest IoU first, box IoU > 0.5 (support_eval.match).
  - Voting: per crop, all boxes of the 16 samples are clustered greedily ("vote-NMS"): the box supported by the
    most other samples (IoU > 0.5) seeds a cluster; from every other sample its best-IoU box with the seed
    (IoU > 0.5) joins. A cluster has at most one box per sample, so its vote v = number of samples (1..16).
    Fused box = coordinate-wise median of the members. Keeping clusters with v >= m, m = 16..1, traces a
    precision-recall curve.
  - Operating points between two thresholds are reached by randomising between them, i.e. linear interpolation
    in (FP, TP) count space (Davis & Goadrich 2006), not in (precision, recall) space.
  - CIs: 2000 paired crop bootstraps (seed 0), every statistic of a draw from the same resampled crops.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
Q2A = Path("/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
K = 16
IOU = 0.5
B_DRAWS = 2000

ARMS = {  # 16-sample arm -> label, model, start arm, training steps of the sampled adapter
    "s9-h1c128": {"label": "9B SFT start (H1@128)", "model": "9B", "start": None, "steps": 0},
    "g6x": {"label": "9B GRPO-PQ (G6x)", "model": "9B", "start": "s9-h1c128", "steps": 433},
    "g8x": {"label": "9B GRPO-PQ+count (G8x)", "model": "9B", "start": "s9-h1c128", "steps": 357},
    "c2x": {"label": "9B continued SFT (C2x)", "model": "9B", "start": "s9-h1c128", "steps": 800},
    "q3a-obj025": {"label": "9B GRPO-obj lambda=0.25", "model": "9B", "start": "s9-h1c128", "steps": 300},
    "q3a-obj050": {"label": "9B GRPO-obj lambda=0.5", "model": "9B", "start": "s9-h1c128", "steps": 300},
    "s27-h2c128": {"label": "27B SFT start (H2@128)", "model": "27B", "start": None, "steps": 0},
    "g7": {"label": "27B GRPO-PQ (G7)", "model": "27B", "start": "s27-h2c128", "steps": 429},
}
# Greedy outputs per arm. "final" = exactly the weights that the 16-sample arm used.
GREEDY = {
    "s9-h1c128": {"final": RUNS / "g6x-9b448c128-pq/before",
                  "unmerged_sft_step128": RUNS / "h1-9b-d4-sft448/evaluations/step-128"},
    "g6x": {"final": RUNS / "g6x-9b448c128-pq/after", "step150": RUNS / "g6x-9b448c128-pq/evaluations/step-150",
            "step300": RUNS / "g6x-9b448c128-pq/evaluations/step-300"},
    "g8x": {"final": RUNS / "g8x-9b448c128-pqcount/after",
            "step150": RUNS / "g8x-9b448c128-pqcount/evaluations/step-150",
            "step300": RUNS / "g8x-9b448c128-pqcount/evaluations/step-300"},
    "c2x": {"final": RUNS / "c2x-9b448c128-sftcont/after",
            **{f"step{s}": RUNS / f"c2x-9b448c128-sftcont/evaluations/step-{s}" for s in (150, 300, 450, 600, 750)}},
    "q3a-obj025": {"final": RUNS / "q3a-obj025-9b448c128/after",
                   "step150": RUNS / "q3a-obj025-9b448c128/evaluations/step-150"},
    "q3a-obj050": {"final": RUNS / "q3a-obj050-9b448c128/after",
                   "step150": RUNS / "q3a-obj050-9b448c128/evaluations/step-150"},
    "s27-h2c128": {"final": RUNS / "g7-27b448c128-pq/before",
                   "unmerged_sft_step128": RUNS / "h2-27b-d4-sft448/evaluations/step-128"},
    "g7": {"final": RUNS / "g7-27b448c128-pq/after", "step150": RUNS / "g7-27b448c128-pq/evaluations/step-150",
           "step300": RUNS / "g7-27b448c128-pq/evaluations/step-300"},
}
# Greedy-only replicates from the SAME start adapters (same init sha256; no 16-sample arm). g7r, g8r: before/ is
# byte-identical to the merged start. g9, g12: resumed from their try2 checkpoints (steps 50 / 100) of the same
# start. g7b: G7 resumed at step 429 and run to 800.
GREEDY_ONLY = {
    "g7r": {"label": "27B GRPO-PQ seed 43 (G7r)", "model": "27B", "start": "s27-h2c128", "steps": 404},
    "g9": {"label": "27B GRPO-PQ+count (G9)", "model": "27B", "start": "s27-h2c128", "steps": 438},
    "g7b": {"label": "27B GRPO-PQ, G7 continued (G7b)", "model": "27B", "start": "s27-h2c128", "steps": 800},
    "g8r": {"label": "9B GRPO-PQ+count seed 43 (G8r)", "model": "9B", "start": "s9-h1c128", "steps": 190},
    "g12": {"label": "9B GRPO-PQ+count T=1.3 (G12)", "model": "9B", "start": "s9-h1c128", "steps": 711},
}
META = {**ARMS, **GREEDY_ONLY}
GREEDY.update({
    "g7r": {"final": RUNS / "g7r-27b448c128-pq-seed43/after",
            "step150": RUNS / "g7r-27b448c128-pq-seed43/evaluations/step-150",
            "step300": RUNS / "g7r-27b448c128-pq-seed43/evaluations/step-300"},
    "g9": {"final": RUNS / "g9-27b448c128-pqcount-try3/after",
           "step150": RUNS / "g9-27b448c128-pqcount-try3/evaluations/step-150",
           "step300": RUNS / "g9-27b448c128-pqcount-try3/evaluations/step-300"},
    "g7b": {"final": RUNS / "g7b-27b448c128-pq-resume429/after",
            **{f"step{s}": RUNS / f"g7b-27b448c128-pq-resume429/evaluations/step-{s}" for s in (450, 600, 750)}},
    "g8r": {"final": RUNS / "g8r-9b448c128-pqcount-seed43/after",
            "step150": RUNS / "g8r-9b448c128-pqcount-seed43/evaluations/step-150"},
    "g12": {"final": RUNS / "g12-9b448c128-pqcount-t13-try3/after",
            **{f"step{s}": RUNS / f"g12-9b448c128-pqcount-t13-try3/evaluations/step-{s}" for s in (150, 300, 450, 600)}},
})
# Every GRPO run's before/ is the same merged start; checked in step 3.
SAME_START = {"s9-h1c128": [RUNS / f"{r}/before" for r in ("g8x-9b448c128-pqcount", "c2x-9b448c128-sftcont",
                                                             "q3a-obj025-9b448c128", "q3a-obj050-9b448c128",
                                                             "g8r-9b448c128-pqcount-seed43")],
              "s27-h2c128": [RUNS / "g7r-27b448c128-pq-seed43/before"]}


# ---------------------------------------------------------------- verbatim project code (commit 0f3ce28)
_COMPLETION = re.compile(r"(?:<think>(?:(?!</?think>).)*</think>\s*)?<answer>(.*?)</answer>", re.DOTALL)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _coordinates(value, length, name):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} must be a JSON array of length {length}")
    result = []
    for coordinate in value:
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
            raise ValueError(f"{name} coordinates must be numbers, not booleans")
        try:
            number = float(coordinate)
        except OverflowError as error:
            raise ValueError(f"{name} coordinates must be finite") from error
        if not math.isfinite(number):
            raise ValueError(f"{name} coordinates must be finite")
        result.append(number)
    return tuple(result)


def parse_completion(text, *, width, height, max_objects=8):
    """nucleus_rl.rewards.parse_completion: (valid, [(box, point), ...])."""
    if not isinstance(text, str) or len(text) > 65536:
        return False, []
    found = _COMPLETION.fullmatch(text.strip())
    if found is None:
        return False, []
    try:
        payload = json.loads(found.group(1), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        if not isinstance(payload, dict) or set(payload) != {"objects"}:
            raise ValueError("Answer must contain exactly the objects key")
        entries = payload["objects"]
        if not isinstance(entries, list) or len(entries) > max_objects:
            raise ValueError("too many objects")
        objects = []
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"box", "point"}:
                raise ValueError("Each object must contain exactly box and point")
            box = _coordinates(entry["box"], 4, "box")
            point = _coordinates(entry["point"], 2, "point")
            x0, y0, x1, y1 = box
            x, y = point
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError("Box must have positive area and lie inside the image")
            if not (x0 <= x < x1 and y0 <= y < y1):
                raise ValueError("Point must lie inside the half-open box")
            objects.append((box, point))
        return True, objects
    except (ValueError, TypeError, RecursionError):
        return False, []


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def gt_instances(mask, sliver_ids=None, truncated_ids=None):
    labels = np.asarray(mask).astype(np.int64)
    slivers = set(sliver_ids or [])
    truncated = set(truncated_ids or [])
    result = []
    for gid in np.unique(labels[labels > 0]):
        yx = np.argwhere(labels == gid)
        area = int(len(yx))
        sliver = int(gid) in slivers if sliver_ids is not None else (int(gid) in truncated and area < 100)
        result.append({"gid": int(gid), "area": area, "sliver": bool(sliver),
                       "box": [int(yx[:, 1].min()), int(yx[:, 0].min()), int(yx[:, 1].max()) + 1,
                               int(yx[:, 0].max()) + 1]})
    return result


def match_pairs(pred_boxes, gt_boxes, threshold=IOU):
    """support_eval.match, returning the (pred, gt) pairs instead of only the matched GT indices."""
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred_boxes) for j, g in enumerate(gt_boxes)),
                   reverse=True)
    used_pred, used_gt, out = set(), set(), []
    for value, i, j in pairs:
        if value <= threshold:
            break
        if i not in used_pred and j not in used_gt:
            used_pred.add(i)
            used_gt.add(j)
            out.append((i, j))
    return out


def to_pixels(objects, size):
    """evaluate.objects_to_original for normalized1000: one linear scale, no clipping or rounding."""
    sx, sy = size[0] / 1000, size[1] / 1000
    return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b, _ in objects]


# ---------------------------------------------------------------- data
def load_crops():
    rows = [json.loads(line) for line in open(DATA / "validation.jsonl") if line.strip()]
    assert len(rows) == 64 and all(r["split"] == "validation" for r in rows)
    crops = {}
    for r in rows:
        with Image.open(DATA / r["image_path"]) as im:
            size = im.size
        with Image.open(DATA / r["mask_path"]) as im:
            gt = gt_instances(np.asarray(im), r.get("edge_sliver_instance_ids"), r.get("truncated_instance_ids"))
        crops[r["id"]] = {"size": size, "gt": gt, "gt_boxes": [g["box"] for g in gt]}
    return crops


def load_samples(arm, crops):
    """Per crop: list of 16 box lists (pixels); invalid answers give an empty list. Also the per-sample hits."""
    tiles = {t["id"]: t for t in map(json.loads, open(Q2A / arm / "tiles.jsonl"))}
    texts = {t["id"]: t["texts"] for t in map(json.loads, open(Q2A / arm / "samples.jsonl"))}
    assert set(texts) == set(crops) == set(tiles), arm
    out, mism = {}, {k: 0 for k in ("gt", "gids", "slivers", "hit_counts", "matched_per_sample", "objects",
                                     "invalid")}
    for cid, c in crops.items():
        assert len(texts[cid]) == K, (arm, cid)
        boxes, hits, objects, invalid = [], [], [], 0
        for text in texts[cid]:
            valid, objs = parse_completion(text, width=1000, height=1000, max_objects=8)
            if not valid:
                invalid += 1
                boxes.append([])
                hits.append(set())
                objects.append(0)
                continue
            bx = to_pixels(objs, c["size"])
            boxes.append(bx)
            hits.append({j for _, j in match_pairs(bx, c["gt_boxes"])})
            objects.append(len(bx))
        counts = [sum(j in h for h in hits) for j in range(len(c["gt"]))]
        t = tiles[cid]
        mism["gt"] += t["gt"] != len(c["gt"])
        mism["gids"] += t["gids"] != [g["gid"] for g in c["gt"]]
        mism["slivers"] += t["slivers"] != [g["gid"] for g in c["gt"] if g["sliver"]]
        mism["hit_counts"] += t["hit_counts"] != counts
        mism["matched_per_sample"] += t["matched_per_sample"] != [len(h) for h in hits]
        mism["objects"] += t["objects"] != objects
        mism["invalid"] += t["invalid"] != invalid
        out[cid] = {"boxes": boxes, "hit_counts": counts, "invalid": invalid}
    return out, mism


def load_greedy(path, crops):
    rows = {r["id"]: r for r in map(json.loads, open(Path(path) / "completions.jsonl"))}
    assert set(rows) == set(crops), path
    out, mism = {}, {"valid": 0, "boxes": 0}
    for cid, c in crops.items():
        r = rows[cid]
        valid, objs = parse_completion(r["text"], width=1000, height=1000, max_objects=8)
        bx = to_pixels(objs, c["size"]) if valid else []
        mism["valid"] += bool(valid) != bool(r["format_valid"])
        logged = [o["box"] for o in (r.get("converted_objects") or [])] if r["format_valid"] else []
        mism["boxes"] += len(logged) != len(bx) or any(
            max(abs(a - b) for a, b in zip(p, q)) > 1e-9 for p, q in zip(logged, bx))
        tp = len(match_pairs(bx, c["gt_boxes"]))
        out[cid] = {"boxes": bx, "valid": valid, "tp": tp, "fp": len(bx) - tp, "fn": len(c["gt"]) - tp,
                    "sam_tp": int(r["tp"]), "sam_fp": int(r["fp"]), "sam_fn": int(r["fn"]), "sam_pq": float(r["pq"]),
                    "sam_matched_iou": float(r["pq"]) * (int(r["tp"]) + .5 * int(r["fp"]) + .5 * int(r["fn"]))}
    return out, mism


# ---------------------------------------------------------------- voting
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def cluster(sample_boxes, thr=IOU, fuse="median"):
    """Greedy vote-NMS over the boxes of all samples; at most one box per sample per cluster."""
    owners = np.array([s for s, bs in enumerate(sample_boxes) for _ in bs], dtype=int)
    boxes = np.array([b for bs in sample_boxes for b in bs], dtype=float).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return []
    M = iou_matrix(boxes, boxes)
    M[owners[:, None] == owners[None, :]] = 0.0
    ks = sorted(set(owners.tolist()))
    alive = np.ones(n, bool)
    clusters = []
    while alive.any():
        A = np.where(alive[None, :], M, 0.0)
        best = np.stack([A[:, owners == s].max(1) for s in ks], 1)
        ok = best > thr
        support = 1 + ok.sum(1)
        quality = np.where(ok, best, 0.0).sum(1)
        cand = np.flatnonzero(alive)
        seed = min(cand, key=lambda i: (-support[i], -quality[i], i))
        members = [seed]
        for s in ks:
            if s == owners[seed]:
                continue
            cols = np.flatnonzero((owners == s) & alive)
            if len(cols):
                j = cols[np.argmax(M[seed, cols])]
                if M[seed, j] > thr:
                    members.append(int(j))
        alive[members] = False
        fused = np.median(boxes[members], 0) if fuse == "median" else boxes[seed]
        # members index the flattened (sample-major, then answer-order) box list; sam_check.py fuses points with it
        clusters.append({"votes": len(members), "box": fused.tolist(), "members": [int(i) for i in members],
                         "seed": int(seed)})
    return clusters


def curve_counts(clusters_by_crop, crops, valid_by_crop=None, kmax=K):
    """Per threshold m = 1..kmax and crop: TP, FP. With valid_by_crop, the vote is a fraction of valid samples."""
    ids = list(crops)
    tp = np.zeros((kmax, len(ids)))
    fp = np.zeros((kmax, len(ids)))
    for c_i, cid in enumerate(ids):
        cl = clusters_by_crop[cid]
        for m in range(1, kmax + 1):
            if valid_by_crop is None:
                kept = [x["box"] for x in cl if x["votes"] >= m]
            else:
                nv = max(valid_by_crop[cid], 1)
                kept = [x["box"] for x in cl if x["votes"] / nv >= m / kmax - 1e-12]
            t = len(match_pairs(kept, crops[cid]["gt_boxes"]))
            tp[m - 1, c_i], fp[m - 1, c_i] = t, len(kept) - t
    return tp, fp


def label_clusters(clusters, gt_boxes):
    """COCO-style: clusters in vote order each take the best still-free GT with IoU > 0.5."""
    order = sorted(range(len(clusters)), key=lambda i: (-clusters[i]["votes"], i))
    used, label = set(), [False] * len(clusters)
    for i in order:
        best, bj = IOU, None
        for j, g in enumerate(gt_boxes):
            if j not in used:
                v = box_iou(clusters[i]["box"], g)
                if v > best:
                    best, bj = v, j
        if bj is not None:
            used.add(bj)
            label[i] = True
    return label


# ---------------------------------------------------------------- curve geometry (vectorised over draws)
def _with_origin(fp, tp):
    """Curve points from strictest (m = kmax) to loosest (m = 1), with the origin (keep nothing) prepended."""
    fp, tp = np.atleast_2d(fp), np.atleast_2d(tp)
    z = np.zeros((fp.shape[0], 1))
    return np.hstack([z, fp[:, ::-1]]), np.hstack([z, tp[:, ::-1]])


def tp_at_fp(fp, tp, q):
    """Max TP reachable at FP = q by randomising between neighbouring thresholds. fp, tp: (D, kmax); q: (D,)."""
    F, T = _with_origin(fp, tp)
    q = np.asarray(q, float).reshape(-1, 1)
    f0, f1, t0, t1 = F[:, :-1], F[:, 1:], T[:, :-1], T[:, 1:]
    lo, hi = np.minimum(f0, f1), np.maximum(f0, f1)
    inside = (q >= lo - 1e-9) & (q <= hi + 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(f1 != f0, t0 + (t1 - t0) * (q - f0) / (f1 - f0), np.maximum(t0, t1))
    t = np.where(inside, t, -np.inf)
    out = t.max(1)
    return np.where(np.isfinite(out), out, np.nan)


def tp_at_precision(fp, tp, p):
    """Max TP on the curve with precision >= p (p: (D,))."""
    F, T = _with_origin(fp, tp)
    p = np.asarray(p, float).reshape(-1, 1)
    f0, f1, t0, t1 = F[:, :-1], F[:, 1:], T[:, :-1], T[:, 1:]
    g0, g1 = (1 - p) * t0 - p * f0, (1 - p) * t1 - p * f1
    with np.errstate(invalid="ignore", divide="ignore"):
        cross = np.clip(np.where(g0 != g1, g0 / (g0 - g1), 0.0), 0, 1)
    # TP is linear along a segment; take the feasible end with more TP, or the crossing point.
    up = t1 >= t0
    s_up = np.where(g1 >= 0, 1.0, np.where(g0 >= 0, cross, np.nan))
    s_dn = np.where(g0 >= 0, 0.0, np.where(g1 >= 0, cross, np.nan))
    s = np.where(up, s_up, s_dn)
    t = t0 + s * (t1 - t0)
    t = np.where(np.isnan(t), -np.inf, t)
    out = t.max(1)
    return np.where(np.isfinite(out), out, np.nan)


def fp_at_tp(fp, tp, q):
    """Min FP on the curve that reaches TP = q (for precision at matched recall)."""
    F, T = _with_origin(fp, tp)
    q = np.asarray(q, float).reshape(-1, 1)
    f0, f1, t0, t1 = F[:, :-1], F[:, 1:], T[:, :-1], T[:, 1:]
    lo, hi = np.minimum(t0, t1), np.maximum(t0, t1)
    inside = (q >= lo - 1e-9) & (q <= hi + 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(t1 != t0, f0 + (f1 - f0) * (q - t0) / (t1 - t0), np.minimum(f0, f1))
    f = np.where(inside, f, np.inf)
    out = f.min(1)
    return np.where(np.isfinite(out), out, np.nan)


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.divide(2 * tp, d, out=np.zeros_like(np.asarray(d, float)), where=d > 0)


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


# ---------------------------------------------------------------- main
def main():
    crops = load_crops()
    ids = list(crops)
    n_crops = len(ids)
    gt_n = np.array([len(crops[c]["gt"]) for c in ids], float)
    GT = int(gt_n.sum())
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, n_crops, n_crops), minlength=n_crops) for _ in range(B_DRAWS)])
    W = W.astype(float)  # (B, crops): a draw's total = per-crop counts @ W.T
    gt_b = W @ gt_n  # (B,)
    res = {"setup": {"crops": n_crops, "gt": GT, "k": K, "temperature": 1.0, "iou": IOU, "bootstrap": B_DRAWS,
                     "match": "box IoU > 0.5, greedy one-to-one (support_eval.match); no SAM",
                     "voting": "greedy vote-NMS across the 16 samples, <= 1 box per sample per cluster, "
                               "median-fused box, keep clusters with votes >= m",
                     "interpolation": "linear in (FP, TP) counts between neighbouring thresholds (randomised "
                                      "threshold), origin = keep nothing"}}

    # ---- step 1: verify GT, parser, conversion and matching against tiles.jsonl
    samples, verify = {}, {}
    for arm in ARMS:
        samples[arm], mism = load_samples(arm, crops)
        verify[arm] = mism
    assert all(v == 0 for v in verify["s9-h1c128"].values()), verify["s9-h1c128"]
    res["step1_verification"] = {"gt_total": GT, "gt_no_sliver": int(sum(not g["sliver"] for c in ids
                                                                          for g in crops[c]["gt"])),
                                 "mismatches_vs_tiles_jsonl": verify}

    # ---- step 3a: greedy outputs
    greedy, gverify = {}, {}
    for arm, sources in GREEDY.items():
        for tag, path in sources.items():
            greedy[(arm, tag)], gverify[f"{arm}:{tag}"] = load_greedy(path, crops)
    same_start = {}
    for arm, paths in SAME_START.items():
        ref = {c: greedy[(arm, "final")][c]["boxes"] for c in ids}
        for p in paths:
            other, _ = load_greedy(p, crops)
            same_start[str(p.relative_to(RUNS))] = sum(other[c]["boxes"] != ref[c] for c in ids)
    res["step3_greedy_verification"] = {"parse_vs_logged_mismatches": gverify,
                                        "other_runs_before_vs_g6x_before_crops_differing": same_start}

    def gcounts(arm, tag):
        g = greedy[(arm, tag)]
        return (np.array([g[c]["tp"] for c in ids], float), np.array([g[c]["fp"] for c in ids], float))

    greedy_table = {}
    for (arm, tag), g in greedy.items():
        tp = sum(g[c]["tp"] for c in ids)
        fp = sum(g[c]["fp"] for c in ids)
        stp, sfp, sfn = (sum(g[c][k] for c in ids) for k in ("sam_tp", "sam_fp", "sam_fn"))
        greedy_table[f"{arm}:{tag}"] = {
            "box_tp": tp, "box_fp": fp, "box_fn": GT - tp, "boxes": tp + fp, "box_precision": r(tp / max(tp + fp, 1)),
            "box_recall": r(tp / GT), "box_f1": r(2 * tp / (2 * tp + fp + GT - tp)),
            "invalid": sum(not g[c]["valid"] for c in ids),
            "sam_tp": stp, "sam_fp": sfp, "sam_fn": sfn,
            "sam_mean_pq": r(np.mean([g[c]["sam_pq"] for c in ids])),
            "sam_pooled_pq": r(sum(g[c]["sam_matched_iou"] for c in ids) / (stp + .5 * sfp + .5 * sfn))}
    res["greedy_points"] = greedy_table

    # ---- step 2: voting curves for all arms
    clusters = {arm: {c: cluster(samples[arm][c]["boxes"]) for c in ids} for arm in ARMS}
    counts = {arm: curve_counts(clusters[arm], crops) for arm in ARMS}
    valid_n = {arm: {c: K - samples[arm][c]["invalid"] for c in ids} for arm in ARMS}
    counts_validnorm = {arm: curve_counts(clusters[arm], crops, valid_n[arm]) for arm in ARMS}

    def curve_table(tp, fp):
        TP, FP = tp.sum(1), fp.sum(1)
        rows = []
        for m in range(1, K + 1):
            t, f = TP[m - 1], FP[m - 1]
            rows.append({"m": m, "tp": int(t), "fp": int(f), "fn": int(GT - t), "boxes": int(t + f),
                         "precision": r(t / (t + f)) if t + f else None, "recall": r(t / GT),
                         "f1": r(2 * t / (2 * t + f + GT - t))})
        return rows

    def loo_best_f1(tp, fp):
        """Leave-one-crop-out choice of m (best F1 on the other 63 crops), scored on the held-out crop."""
        TP, FP = tp.sum(1), fp.sum(1)
        ctp = cfp = 0.0
        chosen = []
        for c_i in range(n_crops):
            t, f, g = TP - tp[:, c_i], FP - fp[:, c_i], GT - gt_n[c_i]
            m = int(np.argmax(f1(t, f, g - t)))
            chosen.append(m + 1)
            ctp += tp[m, c_i]
            cfp += fp[m, c_i]
        return {"cv_f1": r(2 * ctp / (2 * ctp + cfp + GT - ctp)), "cv_tp": int(ctp), "cv_fp": int(cfp),
                "m_chosen": sorted(set(chosen))}

    voting = {}
    for arm in ARMS:
        tp, fp = counts[arm]
        TPb, FPb = tp @ W.T, fp @ W.T  # (K, B)
        F1 = f1(tp.sum(1), fp.sum(1), GT - tp.sum(1))
        F1b = f1(TPb, FPb, gt_b[None, :] - TPb).max(0)
        best = int(np.argmax(F1))
        all_boxes = sum(len(b) for c in ids for b in samples[arm][c]["boxes"])
        all_tp = sum(len(match_pairs(b, crops[c]["gt_boxes"])) for c in ids for b in samples[arm][c]["boxes"])
        n_cl = sum(len(clusters[arm][c]) for c in ids)
        tpv, fpv = counts_validnorm[arm]
        voting[arm] = {
            "label": ARMS[arm]["label"], "adapter_steps": ARMS[arm]["steps"],
            "curve": curve_table(tp, fp),
            "best_f1": {"m": best + 1, "f1": r(F1[best]), "f1_ci_of_max": ci(F1b),
                        "precision": r(tp.sum(1)[best] / (tp.sum(1)[best] + fp.sum(1)[best])),
                        "recall": r(tp.sum(1)[best] / GT), "tp": int(tp.sum(1)[best]), "fp": int(fp.sum(1)[best])},
            "best_f1_loo_cv": loo_best_f1(tp, fp),
            "max_recall_m1": r(tp.sum(1)[0] / GT),
            "clusters": n_cl, "clusters_per_crop": r(n_cl / n_crops, 2),
            "single_sample_point": {"precision": r(all_tp / all_boxes), "recall": r(all_tp / (K * GT)),
                                    "boxes_per_sample": r(all_boxes / (K * n_crops), 3),
                                    "f1": r(2 * all_tp / (2 * all_tp + (all_boxes - all_tp) + (K * GT - all_tp)))},
            "invalid_samples": int(sum(samples[arm][c]["invalid"] for c in ids)),
            "best_f1_valid_normalised_votes": r(f1(tpv.sum(1), fpv.sum(1), GT - tpv.sum(1)).max()),
        }
    res["voting_curves"] = voting

    # ---- steps 3b/4: every greedy point against its start's voting curve (and its own arm's curve)
    def point_vs_curve(gtp, gfp, ref_tp, ref_fp):
        """Point stats + bootstrap. gtp/gfp: per-crop greedy counts; ref_*: (K, crops) voting counts."""
        out = {}
        for mode, w in (("point", np.ones((1, n_crops))), ("boot", W)):
            Tg, Fg = w @ gtp, w @ gfp
            G = w @ gt_n
            Rt, Rf = (ref_tp @ w.T).T, (ref_fp @ w.T).T  # (D, K)
            Pg = Tg / np.maximum(Tg + Fg, 1e-12)
            tp_ref_at_fp = tp_at_fp(Rf, Rt, Fg)
            tp_ref_at_p = tp_at_precision(Rf, Rt, Pg)
            fp_ref_at_tp = fp_at_tp(Rf, Rt, Tg)
            p_ref_at_r = Tg / (Tg + fp_ref_at_tp)
            ref_best_f1 = f1(Rt, Rf, G[:, None] - Rt).max(1)
            out[mode] = {
                "dTP_at_matched_FP": Tg - tp_ref_at_fp,
                "ref_TP_at_matched_FP": tp_ref_at_fp,
                "dRecall_at_matched_precision": (Tg - tp_ref_at_p) / G,
                "ref_recall_at_matched_precision": tp_ref_at_p / G,
                "dPrecision_at_matched_recall": Pg - p_ref_at_r,
                "ref_precision_at_matched_recall": p_ref_at_r,
                "greedy_f1_minus_ref_best_f1": f1(Tg, Fg, G - Tg) - ref_best_f1,
            }
        return {k: {"value": r(out["point"][k][0], 4), "ci95": [r(v, 4) for v in ci(out["boot"][k])]}
                for k in out["point"]}

    vs_start = {}
    for (arm, tag) in greedy:
        start = META[arm]["start"] or arm
        gtp, gfp = gcounts(arm, tag)
        key = f"{arm}:{tag}"
        vs_start[key] = {"reference_curve": start, **point_vs_curve(gtp, gfp, *counts[start])}
        if arm in ARMS and ARMS[arm]["start"]:
            vs_start[key]["vs_own_arm_curve"] = point_vs_curve(gtp, gfp, *counts[arm])
    res["greedy_vs_start_voting"] = vs_start

    # Did training move the greedy point toward/above the start's frontier? Paired difference of the two distances:
    # (trained greedy - start curve at its FP) - (start greedy - start curve at its FP). ~0 = moved along the curve.
    def dist(arm, tag, w):
        s = META[arm]["start"] or arm
        gtp, gfp = gcounts(arm, tag)
        Rt, Rf = (counts[s][0] @ w.T).T, (counts[s][1] @ w.T).T
        return w @ gtp - tp_at_fp(Rf, Rt, w @ gfp)
    moved = {}
    one = np.ones((1, n_crops))
    for (arm, tag) in greedy:
        if not META[arm]["start"]:
            continue
        s = META[arm]["start"]
        pt = dist(arm, tag, one)[0] - dist(s, "final", one)[0]
        bt = dist(arm, tag, W) - dist(s, "final", W)
        moved[f"{arm}:{tag}"] = {"dTP_distance_change": r(pt, 2), "ci95": [r(v, 2) for v in ci(bt)]}
    # Run-averages (final adapters of separate GRPO runs from one start; G7b excluded = G7 continued). Paired crop
    # bootstrap of the average: captures evaluation noise on these 64 crops, not seed-to-seed training variance.
    pools = {"9B GRPO (G6x, G8x, G8r, G12, obj0.25, obj0.5)": ["g6x", "g8x", "g8r", "g12", "q3a-obj025", "q3a-obj050"],
             "27B GRPO (G7, G7r, G9)": ["g7", "g7r", "g9"]}
    pooled = {}
    for name, arms in pools.items():
        s = META[arms[0]]["start"]
        d_curve_p = np.mean([dist(a, "final", one)[0] for a in arms])
        d_curve_b = np.mean([dist(a, "final", W) for a in arms], 0)
        mv_p = d_curve_p - dist(s, "final", one)[0]
        mv_b = d_curve_b - dist(s, "final", W)
        pooled[name] = {"runs": arms, "start": s,
                        "mean_dTP_vs_start_voting_at_matched_FP": {"value": r(d_curve_p, 2),
                                                                   "ci95": [r(v, 2) for v in ci(d_curve_b)]},
                        "mean_distance_change_vs_start_greedy": {"value": r(mv_p, 2), "ci95": [r(v, 2) for v in ci(mv_b)]}}
    res["pooled_runs"] = pooled
    res["greedy_distance_to_start_frontier_change"] = {
        "note": "(trained greedy minus start voting curve at matched FP) minus (start greedy minus the same curve at "
                "its FP); TP units; paired bootstrap. ~0: training moved the greedy point along the start's "
                "frontier; > 0: toward/above it.", "by_greedy": moved}

    # ---- step 5: does each trained arm's voting curve dominate its start's?
    fp_grid = [25, 50, 75, 100, 150, 200]
    p_grid = [0.6, 0.7, 0.8, 0.9]
    dominance = {}
    for arm, meta in ARMS.items():
        if not meta["start"]:
            continue
        s = meta["start"]
        out = {}
        for mode, w in (("point", np.ones((1, n_crops))), ("boot", W)):
            At, Af = (counts[arm][0] @ w.T).T, (counts[arm][1] @ w.T).T
            St, Sf = (counts[s][0] @ w.T).T, (counts[s][1] @ w.T).T
            G = w @ gt_n
            d = {}
            for q in fp_grid:
                qq = q * G / GT  # the FP level scales with the draw's GT total (identical for the point estimate)
                d[f"dTP_at_FP{q}"] = tp_at_fp(Af, At, qq) - tp_at_fp(Sf, St, qq)
            for p in p_grid:
                pp = np.full(len(G), p)
                d[f"dRecall_at_P{p}"] = (tp_at_precision(Af, At, pp) - tp_at_precision(Sf, St, pp)) / G
            d["dBestF1"] = f1(At, Af, G[:, None] - At).max(1) - f1(St, Sf, G[:, None] - St).max(1)
            d["dMaxRecall_m1"] = (At[:, 0] - St[:, 0]) / G  # (D, K) layout: column 0 is m = 1
            out[mode] = d
        dominance[arm] = {k: {"value": r(out["point"][k][0], 4), "ci95": [r(v, 4) for v in ci(out["boot"][k])]}
                          for k in out["point"]}
    res["voting_curve_dominance"] = {"fp_grid": fp_grid, "precision_grid": p_grid, "by_arm": dominance}

    # ---- compute-matched: start voting with k = 1, 2, 4, 8, 16 random samples (expected curves)
    sub_rng = np.random.default_rng(1)
    n_sub = 24
    kcurves = {}
    for s in ("s9-h1c128", "s27-h2c128"):
        kcurves[s] = {}
        for k in (1, 2, 4, 8, 16):
            subsets = ([np.arange(K)] if k == K else [np.array([i]) for i in range(K)] if k == 1
                       else [np.sort(sub_rng.choice(K, k, replace=False)) for _ in range(n_sub)])
            tp_acc = np.zeros((k, n_crops))
            fp_acc = np.zeros((k, n_crops))
            for sub in subsets:
                cl = {c: cluster([samples[s][c]["boxes"][i] for i in sub]) for c in ids}
                t, f = curve_counts(cl, crops, kmax=k)
                tp_acc += t
                fp_acc += f
            kcurves[s][k] = (tp_acc / len(subsets), fp_acc / len(subsets))
    compute_matched = {}
    for (arm, tag) in greedy:
        if tag not in ("final",):
            continue
        s = META[arm]["start"] or arm
        gtp, gfp = gcounts(arm, tag)
        row = {}
        for k, (t, f) in kcurves[s].items():
            pt = tp_at_fp(f.sum(1)[None, :], t.sum(1)[None, :], [gfp.sum()])[0]
            bt = tp_at_fp((f @ W.T).T, (t @ W.T).T, W @ gfp)
            row[f"k{k}"] = {"start_TP_at_greedy_FP": r(pt, 2), "dTP_greedy_minus_start": r(gtp.sum() - pt, 2),
                            "ci95": [r(v, 2) for v in ci(W @ gtp - bt)],
                            "start_best_f1": r(f1(t.sum(1), f.sum(1), GT - t.sum(1)).max()),
                            "start_max_fp": r(f.sum(1).max(), 1)}
        compute_matched[f"{arm}:{tag}"] = row
    # sample-equivalent: the k (log2-interpolated) at which the start's k-sample voting reaches the greedy TP at the
    # greedy FP. Per bootstrap draw; ">16" (inf) when even 16 voted samples stay below the greedy point.
    kvals = [1, 2, 4, 8, 16]

    def k_equivalent(d):  # d: (len(kvals), D) greedy minus start-voting TP
        out = np.full(d.shape[1], np.inf)
        for col in range(d.shape[1]):
            v = d[:, col]
            for i, k in enumerate(kvals):
                if np.isfinite(v[i]) and v[i] <= 0:
                    if i == 0 or not np.isfinite(v[i - 1]):
                        out[col] = float(k)
                    else:
                        a, b = v[i - 1], v[i]
                        out[col] = 2 ** (math.log2(kvals[i - 1]) + a / (a - b) * (math.log2(k) - math.log2(kvals[i - 1])))
                    break
        return out

    for (arm, tag) in greedy:
        if tag != "final":
            continue
        s = META[arm]["start"] or arm
        gtp, gfp = gcounts(arm, tag)
        dp = np.array([[gtp.sum() - tp_at_fp(kcurves[s][k][1].sum(1)[None, :], kcurves[s][k][0].sum(1)[None, :],
                                               [gfp.sum()])[0]] for k in kvals])
        db = np.array([W @ gtp - tp_at_fp((kcurves[s][k][1] @ W.T).T, (kcurves[s][k][0] @ W.T).T, W @ gfp)
                       for k in kvals])
        pt = k_equivalent(dp)[0]
        bt = k_equivalent(db)
        q = np.percentile(np.where(np.isfinite(bt), bt, 1e9), [2.5, 97.5])  # censored draws sort last
        compute_matched[f"{arm}:{tag}"]["sample_equivalent_k"] = {
            "value": r(pt, 1) if np.isfinite(pt) else ">16",
            "ci95": [r(x, 1) if x < 1e9 else ">16" for x in q],
            "share_of_draws_above_16": r(np.mean(~np.isfinite(bt)), 3)}
    res["compute_matched_start_voting"] = {
        "note": "start voting with k random samples (mean of 24 random subsets for k < 16; k = 1 is a single T=1 "
                "sample with every box kept). NaN TP = greedy FP outside the k-curve's range. sample_equivalent_k = "
                "number of voted start samples whose curve passes through the greedy point (log2 interpolation).",
        "by_greedy_point": compute_matched,
        "k_curves": {s: {f"k{k}": {"tp": [r(x, 2) for x in t.sum(1)], "fp": [r(x, 2) for x in f.sum(1)]}
                         for k, (t, f) in kc.items()} for s, kc in kcurves.items()}}

    # ---- learned-threshold test at the instance level
    # (a) start clusters: does the trained model's greedy answer keep a start cluster depending only on its votes,
    #     or does it prefer the correct ones at equal votes? Mantel-Haenszel odds ratio over vote strata.
    start_cl = {s: {c: clusters[s][c] for c in ids} for s in ("s9-h1c128", "s27-h2c128")}
    start_lab = {s: {c: label_clusters(start_cl[s][c], crops[c]["gt_boxes"]) for c in ids} for s in start_cl}
    strata = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]

    def keep_table(arm, tag):
        s = META[arm]["start"] or arm
        rows = []  # (crop index, votes, is_tp, kept)
        novel_tp = novel_fp = 0
        for c_i, c in enumerate(ids):
            cl = start_cl[s][c]
            gb = greedy[(arm, tag)][c]["boxes"]
            pairs = match_pairs(gb, [x["box"] for x in cl])
            kept = {j for _, j in pairs}
            matched_g = {i for i, _ in pairs}
            gt_pairs = dict(match_pairs(gb, crops[c]["gt_boxes"]))
            for i in range(len(gb)):
                if i not in matched_g:
                    if i in gt_pairs:
                        novel_tp += 1
                    else:
                        novel_fp += 1
            for j, x in enumerate(cl):
                rows.append((c_i, x["votes"], start_lab[s][c][j], j in kept))
        return np.array(rows, dtype=float), novel_tp, novel_fp

    def mh_or(rows, w=None):
        """Mantel-Haenszel common odds ratio (kept vs not) x (TP vs FP) over vote strata; crop weights w."""
        wt = np.ones(len(rows)) if w is None else w[rows[:, 0].astype(int)]
        num = den = 0.0
        for lo, hi in strata:
            s = (rows[:, 1] >= lo) & (rows[:, 1] <= hi)
            if not s.any():
                continue
            tpk = (wt * s * (rows[:, 2] == 1) * (rows[:, 3] == 1)).sum()
            tpn = (wt * s * (rows[:, 2] == 1) * (rows[:, 3] == 0)).sum()
            fpk = (wt * s * (rows[:, 2] == 0) * (rows[:, 3] == 1)).sum()
            fpn = (wt * s * (rows[:, 2] == 0) * (rows[:, 3] == 0)).sum()
            n = tpk + tpn + fpk + fpn
            if n > 0:
                num += tpk * fpn / n
                den += tpn * fpk / n
        return num / den if den > 0 else np.nan

    threshold_test = {}
    for (arm, tag) in greedy:
        if tag not in ("final", "unmerged_sft_step128", "step300"):
            continue
        rows, ntp, nfp = keep_table(arm, tag)
        by_stratum = []
        for lo, hi in strata:
            s = (rows[:, 1] >= lo) & (rows[:, 1] <= hi)
            tp_s, fp_s = s & (rows[:, 2] == 1), s & (rows[:, 2] == 0)
            by_stratum.append({"votes": f"{lo}-{hi}", "tp_clusters": int(tp_s.sum()), "fp_clusters": int(fp_s.sum()),
                               "keep_rate_tp": r(rows[tp_s, 3].mean()) if tp_s.any() else None,
                               "keep_rate_fp": r(rows[fp_s, 3].mean()) if fp_s.any() else None})
        orp = mh_or(rows)
        orb = np.array([mh_or(rows, W[b]) for b in range(B_DRAWS)])
        # a pure-threshold reference: keep start clusters with votes >= m at the m whose kept count is closest
        kept_n = int(rows[:, 3].sum())
        threshold_test[f"{arm}:{tag}"] = {
            "start_clusters": int(len(rows)), "kept_start_clusters": kept_n,
            "greedy_boxes_not_in_any_start_cluster": {"tp": ntp, "fp": nfp},
            "keep_rate_by_start_votes": by_stratum,
            "mh_odds_ratio_keep_tp_vs_fp_given_votes": {"value": r(orp, 3), "ci95": [r(v, 3) for v in ci(orb)],
                                                        "log_or_boot_sd": r(np.nanstd(np.log(orb)), 3)},
        }
    # paired differences of log OR: trained final vs start greedy (same start clusters)
    for arm, meta in META.items():
        if not meta["start"]:
            continue
        s = meta["start"]
        ra, _, _ = keep_table(arm, "final")
        rs, _, _ = keep_table(s, "final")
        d = np.array([math.log(mh_or(ra, W[b])) - math.log(mh_or(rs, W[b])) for b in range(B_DRAWS)])
        threshold_test[f"{arm}:final"]["log_or_minus_start_greedy"] = {
            "value": r(math.log(mh_or(ra)) - math.log(mh_or(rs)), 3), "ci95": [r(v, 3) for v in ci(d)]}
    # run-average of the paired log-OR difference (same pools as pooled_runs)
    pooled_or = {}
    for name, arms in pools.items():
        s = META[arms[0]]["start"]
        rs, _, _ = keep_table(s, "final")
        tabs = [keep_table(a, "final")[0] for a in arms]
        pt = np.mean([math.log(mh_or(t)) for t in tabs]) - math.log(mh_or(rs))
        bt = np.array([np.mean([math.log(mh_or(t, W[b])) for t in tabs]) - math.log(mh_or(rs, W[b]))
                       for b in range(B_DRAWS)])
        pooled_or[name] = {"mean_log_or_minus_start_greedy": r(pt, 3), "ci95": [r(v, 3) for v in ci(bt)],
                           "odds_ratio_factor": r(math.exp(pt), 2)}
    res["pooled_runs_log_or"] = pooled_or
    res["learned_threshold_test"] = {
        "note": "Units = clusters of the START's 16 samples (TP/FP by COCO-style vote-order matching). 'kept' = "
                "the greedy answer of the model has a box with IoU > 0.5 to the cluster (one-to-one). If a "
                "trained model only moved a threshold on the start's own confidence, then at equal start votes it "
                "would keep TP and FP clusters alike (odds ratio ~ the start greedy's own). A higher OR means "
                "it separates right from wrong better than the start's vote count does.",
        "strata": [f"{lo}-{hi}" for lo, hi in strata], "by_greedy": threshold_test}

    # (b) per nucleus: P(greedy finds nucleus | start hit count c)
    per_nucleus = {}
    for s in ("s9-h1c128", "s27-h2c128"):
        cnt = np.concatenate([samples[s][c]["hit_counts"] for c in ids])
        bins = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 15), (16, 16)]
        per_nucleus[s] = {"start_hit_count_bins": [f"{a}-{b}" for a, b in bins],
                          "nuclei_per_bin": [int(((cnt >= a) & (cnt <= b)).sum()) for a, b in bins], "found": {}}
        for (arm, tag) in greedy:
            if (META[arm]["start"] or arm) != s or tag not in ("final", "unmerged_sft_step128", "step300"):
                continue
            found = np.concatenate([[j in {jj for _, jj in match_pairs(greedy[(arm, tag)][c]["boxes"],
                                                                         crops[c]["gt_boxes"])}
                                     for j in range(len(crops[c]["gt"]))] for c in ids])
            per_nucleus[s]["found"][f"{arm}:{tag}"] = [r(found[(cnt >= a) & (cnt <= b)].mean(), 3)
                                                      for a, b in bins]
            # best single threshold on the start's hit count that reproduces this greedy's found/not-found
            acc = [((cnt >= m) == found).mean() for m in range(1, K + 1)]
            per_nucleus[s]["found"][f"{arm}:{tag}:best_threshold_agreement"] = {
                "m": int(np.argmax(acc)) + 1, "agreement": r(max(acc), 3)}
    res["per_nucleus_found_vs_start_hits"] = per_nucleus

    # pairwise per-nucleus agreement of greedy answers (same 384 nuclei); merged vs unmerged start = noise reference
    def found_vec(arm, tag):
        return np.concatenate([[j in {jj for _, jj in match_pairs(greedy[(arm, tag)][c]["boxes"],
                                                                     crops[c]["gt_boxes"])}
                                for j in range(len(crops[c]["gt"]))] for c in ids])
    agree = {}
    for a, b in ((("s9-h1c128", "final"), ("s9-h1c128", "unmerged_sft_step128")),
                 (("s9-h1c128", "final"), ("g6x", "final")), (("s9-h1c128", "final"), ("g8x", "final")),
                 (("s9-h1c128", "final"), ("c2x", "final")), (("s9-h1c128", "final"), ("q3a-obj025", "final")),
                 (("s27-h2c128", "final"), ("s27-h2c128", "unmerged_sft_step128")),
                 (("s27-h2c128", "final"), ("g7", "final"))):
        fa, fb = found_vec(*a), found_vec(*b)
        texts_differ = sum(greedy[a][c]["boxes"] != greedy[b][c]["boxes"] for c in ids)
        agree[f"{a[0]}:{a[1]} vs {b[0]}:{b[1]}"] = {
            "nuclei_same_status": r((fa == fb).mean(), 3), "found_by_first_only": int((fa & ~fb).sum()),
            "found_by_second_only": int((fb & ~fa).sum()), "crops_with_different_boxes": int(texts_differ)}
    res["greedy_pairwise_agreement"] = agree

    # votes saturate after GRPO: clusters with all 16 votes, and how many of them are FP (COCO-style labels)
    saturation = {}
    for arm in ARMS:
        labs = [(x["votes"], lab) for c in ids
                for x, lab in zip(clusters[arm][c], label_clusters(clusters[arm][c], crops[c]["gt_boxes"]))]
        v16 = [lab for v, lab in labs if v == K]
        saturation[arm] = {"clusters": len(labs), "clusters_with_16_votes": len(v16),
                           "fp_among_16_vote_clusters": int(sum(not x for x in v16)),
                           "tp_among_16_vote_clusters": int(sum(v16))}
    res["vote_saturation"] = saturation

    # ---- ranking quality of the vote count (AUROC of votes, TP vs FP clusters) per arm
    auroc = {}
    for arm in ARMS:
        labs = {c: label_clusters(clusters[arm][c], crops[c]["gt_boxes"]) for c in ids}
        rows = np.array([(c_i, x["votes"], labs[c][j]) for c_i, c in enumerate(ids)
                         for j, x in enumerate(clusters[arm][c])], float)

        def au(w):
            wt = w[rows[:, 0].astype(int)]
            pos, neg = rows[:, 2] == 1, rows[:, 2] == 0
            v = rows[:, 1]
            # weighted Mann-Whitney with ties = 1/2
            levels = np.arange(1, K + 1)
            pw = np.array([(wt * pos * (v == l)).sum() for l in levels])
            nw = np.array([(wt * neg * (v == l)).sum() for l in levels])
            below = np.concatenate([[0], np.cumsum(nw)[:-1]])
            return ((pw * (below + 0.5 * nw)).sum()) / (pw.sum() * nw.sum())
        pt = au(np.ones(n_crops))
        auroc[arm] = {"auroc": r(pt, 3), "ci95": [r(v, 3) for v in ci([au(W[b]) for b in range(B_DRAWS)])],
                      "tp_clusters": int(rows[:, 2].sum()), "fp_clusters": int((rows[:, 2] == 0).sum())}
    res["vote_ranking_auroc"] = auroc

    # ---- sensitivity of the headline number to voting choices (G6x and G7 final greedy vs start voting)
    sens = {}
    for name, kw in {"iou0.4_median": {"thr": 0.4}, "iou0.5_median": {"thr": 0.5}, "iou0.6_median": {"thr": 0.6},
                     "iou0.5_seedbox": {"thr": 0.5, "fuse": "seed"}}.items():
        sens[name] = {}
        for s, arm in (("s9-h1c128", "g6x"), ("s9-h1c128", "g8x"), ("s9-h1c128", "q3a-obj025"),
                       ("s27-h2c128", "g7"), ("s27-h2c128", "g7r")):
            cl = {c: cluster(samples[s][c]["boxes"], **kw) for c in ids}
            t, f = curve_counts(cl, crops)
            gtp, gfp = gcounts(arm, "final")
            pt = gtp.sum() - tp_at_fp(f.sum(1)[None, :], t.sum(1)[None, :], [gfp.sum()])[0]
            bt = W @ gtp - tp_at_fp((f @ W.T).T, (t @ W.T).T, W @ gfp)
            sens[name][f"{arm}:final_vs_{s}"] = {
                "dTP_at_matched_FP": r(pt, 2), "ci95": [r(v, 2) for v in ci(bt)],
                "start_best_f1": r(f1(t.sum(1), f.sum(1), GT - t.sum(1)).max())}
    # valid-normalised votes (threshold on votes / valid samples)
    sens["iou0.5_median_valid_normalised"] = {}
    for s, arm in (("s9-h1c128", "g6x"), ("s9-h1c128", "g8x"), ("s9-h1c128", "q3a-obj025"), ("s27-h2c128", "g7"),
                   ("s27-h2c128", "g7r")):
        t, f = counts_validnorm[s]
        gtp, gfp = gcounts(arm, "final")
        pt = gtp.sum() - tp_at_fp(f.sum(1)[None, :], t.sum(1)[None, :], [gfp.sum()])[0]
        bt = W @ gtp - tp_at_fp((f @ W.T).T, (t @ W.T).T, W @ gfp)
        sens["iou0.5_median_valid_normalised"][f"{arm}:final_vs_{s}"] = {
            "dTP_at_matched_FP": r(pt, 2), "ci95": [r(v, 2) for v in ci(bt)],
            "start_best_f1": r(f1(t.sum(1), f.sum(1), GT - t.sum(1)).max())}
    res["sensitivity"] = sens

    # ---- raw per-crop counts for the plotting script
    res["_per_crop"] = {
        "ids": ids, "gt": gt_n.astype(int).tolist(),
        "voting_tp": {a: counts[a][0].astype(int).tolist() for a in ARMS},
        "voting_fp": {a: counts[a][1].astype(int).tolist() for a in ARMS},
        "greedy_tp": {f"{a}:{t}": gcounts(a, t)[0].astype(int).tolist() for (a, t) in greedy},
        "greedy_fp": {f"{a}:{t}": gcounts(a, t)[1].astype(int).tolist() for (a, t) in greedy},
    }
    (HERE / "results.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print("wrote", HERE / "results.json")


if __name__ == "__main__":
    main()
