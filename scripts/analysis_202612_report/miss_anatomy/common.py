"""Shared loaders for the miss-anatomy analysis (CPU only, existing outputs, validation crops only).

Everything here re-implements, without importing, the project's own rules so that the git worktree is never
touched (importing it would write __pycache__ files):
  - parse_completion   = nucleus_rl/rewards.py::parse_completion (strict answer contract, cap 8 objects)
  - gt_instances/match = scripts/support_eval.py (GT box [x0,y0,x1,y1) from the instance mask, sliver = truncated
                         and area < 100 px, greedy highest-box-IoU-first one-to-one matching at IoU > 0.5)
  - target order       = nucleus_rl/sft_data.py::instance_prompt_objects (SFT targets sorted by
                         (top-edge row, left-edge column, point row, point column, id) after the D4 transform)
The check in verify_hit_counts() reproduces every arm's tiles.jsonl hit counts exactly before any analysis runs.

Run every script in this folder with  /Users/conny/miniconda3/bin/python -E -B <script>.py
(-I would hide numpy/PIL/matplotlib, which live in the user site-packages here; -B writes no bytecode).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
# Whole 1000 px masks of the same 4 VALIDATION source images (MoNuSeg 2018 *training* release, not the official test
# set). Every validation crop is an exact window of these (checked in load_crops), with the same instance ids, so the
# full area of a nucleus that the crop cuts is known.
WHOLE = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_stitch_v1")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
Q2A = Path("/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results")
CROP = 128          # crop side in pixels
FRAME = 1000        # normalized coordinate frame of the answers
CAP = 8             # answer cap (max_objects)

# k = 16 sampling arms (support_eval.py outputs, T = 1, 448 px input, final adapters)
SAMPLED_ARMS = {
    "s9-h1c128": "9B start (SFT H1@128)",
    "g6x": "9B GRPO-PQ (G6x, final=433 steps)",
    "g8x": "9B GRPO-PQ+count (G8x, final=357 steps)",
    "c2x": "9B continued SFT (C2x, final=800 steps)",
    "q3a-obj025": "9B GRPO-obj lambda=0.25 (300 steps)",
    "q3a-obj050": "9B GRPO-obj lambda=0.5 (300 steps)",
    "s27-h2c128": "27B start (SFT H2@128)",
    "g7": "27B GRPO-PQ (G7, final)",
}
START_OF = {"g6x": "s9-h1c128", "g8x": "s9-h1c128", "c2x": "s9-h1c128", "q3a-obj025": "s9-h1c128",
            "q3a-obj050": "s9-h1c128", "g7": "s27-h2c128"}
SHORT = {"s9-h1c128": "9B start", "g6x": "GRPO-PQ", "g8x": "GRPO-PQ+count", "c2x": "cont. SFT",
         "q3a-obj025": "GRPO-obj .25", "q3a-obj050": "GRPO-obj .5", "s27-h2c128": "27B start", "g7": "27B GRPO-PQ"}

# greedy evaluations (official SAM2.1-tiny masks): run folder -> stages
GREEDY = {
    "9B start": ("g6x-9b448c128-pq", "before"),
    "GRPO-PQ@150": ("g6x-9b448c128-pq", "evaluations/step-150"),
    "GRPO-PQ@300": ("g6x-9b448c128-pq", "evaluations/step-300"),
    "GRPO-PQ final(433)": ("g6x-9b448c128-pq", "after"),
    "GRPO-PQ+count@150": ("g8x-9b448c128-pqcount", "evaluations/step-150"),
    "GRPO-PQ+count@300": ("g8x-9b448c128-pqcount", "evaluations/step-300"),
    "GRPO-PQ+count final(357)": ("g8x-9b448c128-pqcount", "after"),
    "GRPO-PQ+count s43@150": ("g8r-9b448c128-pqcount-seed43", "evaluations/step-150"),
    "GRPO-PQ+count s43 final": ("g8r-9b448c128-pqcount-seed43", "after"),
    "cont. SFT@150": ("c2x-9b448c128-sftcont", "evaluations/step-150"),
    "cont. SFT@300": ("c2x-9b448c128-sftcont", "evaluations/step-300"),
    "cont. SFT@450": ("c2x-9b448c128-sftcont", "evaluations/step-450"),
    "cont. SFT@600": ("c2x-9b448c128-sftcont", "evaluations/step-600"),
    "cont. SFT@750": ("c2x-9b448c128-sftcont", "evaluations/step-750"),
    "cont. SFT final(800)": ("c2x-9b448c128-sftcont", "after"),
    "GRPO-obj .25@150": ("q3a-obj025-9b448c128", "evaluations/step-150"),
    "GRPO-obj .25@300": ("q3a-obj025-9b448c128", "after"),
    "GRPO-obj .5@150": ("q3a-obj050-9b448c128", "evaluations/step-150"),
    "GRPO-obj .5@300": ("q3a-obj050-9b448c128", "after"),
    "27B start": ("g7-27b448c128-pq", "before"),
    "27B GRPO-PQ@150": ("g7-27b448c128-pq", "evaluations/step-150"),
    "27B GRPO-PQ@300": ("g7-27b448c128-pq", "evaluations/step-300"),
    "27B GRPO-PQ final": ("g7-27b448c128-pq", "after"),
    "27B GRPO-PQ s43@300": ("g7r-27b448c128-pq-seed43", "evaluations/step-300"),
    "27B GRPO-PQ s43 final": ("g7r-27b448c128-pq-seed43", "after"),
}
GREEDY_START = {k: ("27B start" if k.startswith("27B") else "9B start") for k in GREEDY}

# Ruifrok & Johnston H&E vectors, same matrix and optical-density convention as paper-1119/q2b_dropped_boxes.py
HED_INV = np.linalg.inv(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))


# ----------------------------------------------------------------------------------------------- answer parsing
_COMPLETION = re.compile(r"(?:<think>(?:(?!</?think>).)*</think>\s*)?<answer>(.*?)</answer>", re.DOTALL)


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def _reject(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _coords(value, n, name):
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(f"{name} must be a JSON array of length {n}")
    out = []
    for c in value:
        if isinstance(c, bool) or not isinstance(c, (int, float)):
            raise ValueError(f"{name} coordinates must be numbers")
        c = float(c)
        if not math.isfinite(c):
            raise ValueError(f"{name} coordinates must be finite")
        out.append(c)
    return out


def parse_answer(text, max_objects=CAP, size=FRAME):
    """(valid, objects, error). objects = list of (box[4], point[2]) in the 0-1000 frame, in emission order.

    Mirrors nucleus_rl.rewards.parse_completion. On an invalid answer, error names the first failed rule.
    """
    if not isinstance(text, str):
        return False, [], "not text"
    if len(text) > 65536:
        return False, [], "too long"
    m = _COMPLETION.fullmatch(text.strip())
    if m is None:
        return False, [], "no complete answer block"
    try:
        payload = json.loads(m.group(1), object_pairs_hook=_unique, parse_constant=_reject)
        if not isinstance(payload, dict) or set(payload) != {"objects"}:
            raise ValueError("answer must contain exactly the objects key")
        entries = payload["objects"]
        if not isinstance(entries, list) or len(entries) > max_objects:
            raise ValueError(f"more than {max_objects} objects")
        objs = []
        for e in entries:
            if not isinstance(e, dict) or set(e) != {"box", "point"}:
                raise ValueError("object keys")
            box, pt = _coords(e["box"], 4, "box"), _coords(e["point"], 2, "point")
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= size and 0 <= y0 < y1 <= size):
                raise ValueError("box outside image or empty")
            if not (x0 <= pt[0] < x1 and y0 <= pt[1] < y1):
                raise ValueError("point outside box")
            objs.append((box, pt))
        return True, objs, None
    except (ValueError, TypeError, RecursionError) as err:
        msg = str(err)
        if msg.startswith(("Expecting", "Extra data", "Invalid", "Unterminated")):
            msg = "malformed JSON"
        return False, [], msg


def invalid_reason(text):
    """Coarse category of why an answer is invalid (None if valid)."""
    ok, _, err = parse_answer(text)
    if ok:
        return None
    if err.startswith("more than"):
        ok9, objs9, _ = parse_answer(text, max_objects=10 ** 6)
        return "over cap (>8 objects), otherwise valid" if ok9 else "over cap (>8 objects) and other errors"
    if err == "no complete answer block":
        return "unfinished / no closing tag"
    return err


def to_pixels(box):
    s = CROP / FRAME
    return [box[0] * s, box[1] * s, box[2] * s, box[3] * s]


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_pairs(pred_boxes, gt_boxes, threshold=0.5):
    """support_eval.match, but returning the (pred index, gt index, IoU) pairs it accepts."""
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred_boxes) for j, g in enumerate(gt_boxes)),
                   reverse=True)
    used_p, used_g, out = set(), set(), []
    for v, i, j in pairs:
        if v <= threshold:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            out.append((i, j, v))
    return out


# ---------------------------------------------------------------------------------------------------- GT + features
def hematoxylin(rgb):
    od = -np.log(np.maximum(rgb.astype(np.float64), 1.0) / 255.0)
    return np.einsum("ij,j->i", od.reshape(-1, 3), HED_INV[:, 0]).reshape(rgb.shape[:2])  # einsum: Accelerate matmul raises spurious FP warnings


def whole_areas():
    """{source_image_id: {instance id: full area in the 1000 px source mask}} for the 4 validation images."""
    out = {}
    for line in open(WHOLE / "whole.jsonl"):
        row = json.loads(line)
        m = np.array(Image.open(WHOLE / row["mask_path"])).astype(np.int64)
        ids, counts = np.unique(m[m > 0], return_counts=True)
        out[row["id"]] = {"mask": m, "area": dict(zip(ids.tolist(), counts.tolist()))}
    return out


def load_crops():
    """64 validation crops, in manifest order, with image, mask and per-nucleus GT records (sorted by gid)."""
    crops = []
    whole = whole_areas()
    for line in open(DATA / "validation.jsonl"):
        row = json.loads(line)
        assert row["split"] == "validation"
        img = np.array(Image.open(DATA / row["image_path"]).convert("RGB"))
        mask = np.array(Image.open(DATA / row["mask_path"])).astype(np.int64)
        x0b, y0b, x1b, y1b = row["bbox_xyxy"]
        assert np.array_equal(whole[row["source_image_id"]]["mask"][y0b:y1b, x0b:x1b], mask), row["id"]
        full_area = whole[row["source_image_id"]]["area"]
        trunc = set(row.get("truncated_instance_ids", []))
        gts = []
        for gid in np.unique(mask[mask > 0]):
            yx = np.argwhere(mask == gid)
            area = int(len(yx))
            cen = yx.mean(axis=0)
            py, px = yx[np.argmin(((yx - cen) ** 2).sum(axis=1))]
            y0, x0 = yx.min(axis=0)
            y1, x1 = yx.max(axis=0) + 1
            gts.append({"gid": int(gid), "area": area, "truncated": int(gid) in trunc,
                        "sliver": int(gid) in trunc and area < 100,
                        "full_area": int(full_area[int(gid)]), "vis_frac": area / full_area[int(gid)],
                        "box": [int(x0), int(y0), int(x1), int(y1)],
                        "centroid": [float(cen[1]), float(cen[0])],
                        "order_key": (int(y0), int(x0), int(py), int(px), int(gid))})
        keys = sorted(g["order_key"] for g in gts)
        for g in gts:
            g["target_rank"] = keys.index(g["order_key"])  # position in the SFT target sequence (0 = first)
        crops.append({"id": row["id"], "source": row["source_image_id"], "bbox": row["bbox_xyxy"],
                      "img": img, "mask": mask, "gts": gts, "H": hematoxylin(img)})
    return crops


def nucleus_features(crops, ring_px=4, near_px=20):
    """One dict per GT nucleus (384), aligned with tiles.jsonl order (crop order, then ascending gid)."""
    rows = []
    disk = np.hypot(*np.mgrid[-ring_px:ring_px + 1, -ring_px:ring_px + 1]) <= ring_px
    for ci, c in enumerate(crops):
        m, H, gts = c["mask"], c["H"], c["gts"]
        fg = m > 0
        bg_med = float(np.median(H[~fg])) if (~fg).any() else float("nan")
        gray = c["img"].astype(float).mean(axis=2)
        n = len(gts)
        dist_to = {g["gid"]: ndimage.distance_transform_edt(m != g["gid"]) for g in gts}
        for g in gts:
            inside = m == g["gid"]
            others = fg & ~inside
            ring = ndimage.binary_dilation(inside, structure=disk) & ~fg
            yy, xx = np.nonzero(inside)
            edge_dist = int(min(xx.min(), yy.min(), CROP - 1 - xx.max(), CROP - 1 - yy.max()))
            cx, cy = g["centroid"]
            other = [o for o in gts if o["gid"] != g["gid"]]
            cdist = [math.hypot(cx - o["centroid"][0], cy - o["centroid"][1]) for o in other]
            bdist = [float(dist_to[g["gid"]][m == o["gid"]].min()) for o in other]
            # shape: elongation from the pixel covariance
            cov = np.cov(np.vstack([xx, yy])) if len(xx) > 2 else np.eye(2)
            ev = np.sort(np.linalg.eigvalsh(cov))
            elong = float(math.sqrt(ev[1] / ev[0])) if ev[0] > 1e-6 else float("nan")
            h_in = float(H[inside].mean())
            h_ring = float(H[ring].mean()) if ring.any() else float("nan")
            rows.append({
                "crop": c["id"], "crop_index": ci, "source": c["source"], "gid": g["gid"],
                "area": g["area"], "log_area": math.log(g["area"]),
                "full_area": g["full_area"], "vis_frac": g["vis_frac"],
                "truncated": g["truncated"], "sliver": g["sliver"],
                "type": "sliver" if g["sliver"] else ("cut" if g["truncated"] else "interior"),
                "n_touching": int(sum(d <= 1.5 for d in bdist)),
                "edge_dist": edge_dist, "touches_edge": edge_dist == 0,
                "cx": cx, "cy": cy, "row": cy / CROP, "col": cx / CROP,
                "nn_centroid": min(cdist) if cdist else float("nan"),
                "nn_boundary": min(bdist) if bdist else float("nan"),
                "touching": bool(bdist and min(bdist) <= 1.5),
                "n_within20": int(sum(d <= near_px for d in cdist)),
                "h_in": h_in, "h_ring": h_ring, "contrast": h_in - h_ring if ring.any() else float("nan"),
                "h_rel_bg": h_in - bg_med,
                "gray_in": float(gray[inside].mean()), "gray_ring": float(gray[ring].mean()) if ring.any() else float("nan"),
                "elongation": elong,
                "box_w": g["box"][2] - g["box"][0], "box_h": g["box"][3] - g["box"][1],
                "crop_gt": n, "target_rank": g["target_rank"],
                "target_rank_norm": g["target_rank"] / (n - 1) if n > 1 else 0.5,
            })
    return rows


# ------------------------------------------------------------------------------------------------- sampled arms
def load_sampled(arm, crops):
    """Re-score the k sampled answers of one arm. Returns per-crop list of per-sample dicts."""
    texts = {json.loads(l)["id"]: json.loads(l)["texts"] for l in open(Q2A / arm / "samples.jsonl")}
    tiles = {json.loads(l)["id"]: json.loads(l) for l in open(Q2A / arm / "tiles.jsonl")}
    out = {}
    for c in crops:
        gt_boxes = [g["box"] for g in c["gts"]]
        samples = []
        for t in texts[c["id"]]:
            ok, objs, err = parse_answer(t)
            boxes = [to_pixels(b) for b, _ in objs]
            pairs = match_pairs(boxes, gt_boxes) if ok else []
            samples.append({"valid": ok, "error": err, "reason": invalid_reason(t) if not ok else None,
                            "objects": objs, "boxes_px": boxes, "pairs": pairs, "text": t})
        out[c["id"]] = {"samples": samples, "tile": tiles[c["id"]]}
    return out


def verify_hit_counts(arm, sampled, crops):
    """Assert the re-scored hit counts equal the arm's tiles.jsonl exactly; return the per-nucleus counts."""
    counts = {}
    for c in crops:
        rec = sampled[c["id"]]
        tile = rec["tile"]
        assert tile["gids"] == [g["gid"] for g in c["gts"]], (arm, c["id"])
        hc = [0] * len(c["gts"])
        for s in rec["samples"]:
            for _, j, _ in s["pairs"]:
                hc[j] += 1
        assert hc == tile["hit_counts"], (arm, c["id"], hc, tile["hit_counts"])
        assert [len(s["objects"]) for s in rec["samples"]] == tile["objects"], (arm, c["id"])
        assert sum(not s["valid"] for s in rec["samples"]) == tile["invalid"], (arm, c["id"])
        assert set(tile["slivers"]) == {g["gid"] for g in c["gts"] if g["sliver"]}, (arm, c["id"])
        for g, h in zip(c["gts"], hc):
            counts[(c["id"], g["gid"])] = h
    return counts


# ------------------------------------------------------------------------------------------------- greedy evals
def load_greedy(name):
    run, stage = GREEDY[name]
    return {json.loads(l)["id"]: json.loads(l) for l in open(RUNS / run / stage / "completions.jsonl")}


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


OUTCOMES = ["hit", "near miss", "loose box", "inside a neighbour's box", "no box", "invalid answer"]


def nucleus_outcomes(sample, gts):
    """What one sampled answer did with each GT nucleus (list aligned with gts).

    hit                       matched one-to-one at box IoU > 0.5 (the support_eval rule)
    near miss                 not matched; an unmatched (false-positive) box overlaps it with IoU in (0.3, 0.5]
    loose box                 best unmatched-box IoU in (0.1, 0.3]
    inside a neighbour's box  no unmatched box over 0.1, but a box matched to another nucleus overlaps it (> 0.1)
    no box                    no box overlaps it with IoU > 0.1
    invalid answer            the whole answer broke the format, so it is scored as empty
    Also returns the best IoU of any box with each nucleus (0 for invalid answers).
    """
    if not sample["valid"]:
        return ["invalid answer"] * len(gts), [0.0] * len(gts)
    boxes = sample["boxes_px"]
    matched_p = {i for i, _, _ in sample["pairs"]}
    matched_g = {j for _, j, _ in sample["pairs"]}
    out, best = [], []
    for j, g in enumerate(gts):
        ious = [box_iou(b, g["box"]) for b in boxes]
        best.append(max(ious) if ious else 0.0)
        if j in matched_g:
            out.append("hit")
            continue
        fp = max([v for i, v in enumerate(ious) if i not in matched_p], default=0.0)
        if fp > 0.3:
            out.append("near miss")
        elif fp > 0.1:
            out.append("loose box")
        elif max(ious, default=0.0) > 0.1:
            out.append("inside a neighbour's box")
        else:
            out.append("no box")
    return out, best


def update_results(key, value):
    """Read-modify-write one top-level key of results.json (scripts run one after another)."""
    path = HERE / "results.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=1, default=json_default))


# plotting: reference categorical palette (dataviz skill, validated: slots 1-4 pass adjacent CVD/normal-vision gates;
# aqua and yellow are < 3:1 on the surface, so every chart carries a legend and direct labels)
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
COLOR = {"s9-h1c128": MUTED, "c2x": "#2a78d6", "g6x": "#eb6834", "g8x": "#1baf7a", "q3a-obj025": "#eda100",
         "q3a-obj050": "#e87ba4", "s27-h2c128": MUTED, "g7": "#eb6834"}


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3, width=0.6)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def crop_bootstrap(ids, stat, n=2000, seed=0):
    """Percentile 95% CI of stat(list_of_crop_ids) over crop resamples (paired: same draws for every arm)."""
    rng = np.random.default_rng(seed)
    ids = list(ids)
    vals = [stat([ids[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(n)]
    vals = np.array([v for v in vals if v is not None and np.isfinite(v)])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
