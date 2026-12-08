"""Shared helpers for the example-image figures (final talk 2026-12-03). Read-only on everything outside figs/.
Uses the eval's own parser (nucleus_rl.rewards.parse_completion) and box matcher (support_eval.match / box_iou),
exactly as paper-1119/analysis/q5_sft_misses.py does. Validation crops only."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/conny/Desktop/RLVR/support-worktree-20261119/scripts")
sys.path.insert(0, "/Users/conny/Desktop/RLVR/support-worktree-20261119")
from nucleus_rl.rewards import parse_completion  # noqa: E402
from support_eval import match, box_iou  # noqa: E402

FIGS = Path(__file__).resolve().parent
NOTES = Path("/Users/conny/Desktop/RLVR/local-notes")
RUNS = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
DATA = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1")
Q2A = NOTES / "paper-1119/analysis/q2a-results"
FABLE = NOTES / "fable-baseline-20261201"
DEMO = NOTES / "outside-the-box-1126/deliverables/demo/cpu-test-20261127-002931"

PAPER, INK, GREY2, GRID = "#ffffff", "#1d1b2e", "#5f5c6b", "#e7e3da"
C_BASE, C_SFT, C_RL, C_FABLE = "#9a978d", "#2a78d6", "#eb6834", "#7a5cc9"
HIT, FA, MISS, CYAN = "#19e36b", "#ff5a1f", "#ffe14d", "#35d0ff"

# key -> (label, completions file, stage colour)
MODELS = {
    "base9b": ("9B, no training", RUNS / "h1-9b-d4-sft448/before/completions.jsonl", C_BASE),
    "fable": ("Claude Fable 5.2, no training", FABLE / "scores/greedy/per_crop.jsonl", C_FABLE),
    "sft9b": ("9B after SFT", RUNS / "h1-9b-d4-sft448/evaluations/step-128/completions.jsonl", C_SFT),
    "rl9b": ("9B after SFT + RL", RUNS / "g6x-9b448c128-pq/after/completions.jsonl", C_RL),
    "sft27b": ("27B after SFT", RUNS / "h2-27b-d4-sft448/evaluations/step-128/completions.jsonl", C_SFT),
    "rl27b": ("27B after SFT + RL", RUNS / "g7-27b448c128-pq/after/completions.jsonl", C_RL),
}


def jl(path):
    return [json.loads(l) for l in open(path)]


MAN = {r["id"]: r for r in jl(DATA / "validation.jsonl")}
assert len(MAN) == 64


def load_models():
    out = {}
    for k, (_, p, _) in MODELS.items():
        out[k] = {r["id"]: r for r in jl(p)}
        assert set(out[k]) == set(MAN), k
    return out


def crop(cid):
    rec = MAN[cid]
    img = np.asarray(Image.open(DATA / rec["image_path"]).convert("RGB"))
    lab = np.asarray(Image.open(DATA / rec["mask_path"])).astype(np.int64)
    gids = [int(g) for g in np.unique(lab[lab > 0])]
    gt_boxes = []
    for g in gids:
        yx = np.argwhere(lab == g)
        gt_boxes.append([yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max() + 1, yx[:, 0].max() + 1])
    return img, lab, gids, gt_boxes


def parse(text, size):
    """(valid, boxes px xyxy, points px xy) as the eval reads the answer (normalized1000, cap 8)."""
    p = parse_completion(text, width=1000, height=1000, max_objects=8)
    if not p.valid:
        return False, [], []
    return True, [[v * size / 1000 for v in o.box] for o in p.objects], [[v * size / 1000 for v in o.point] for o in p.objects]


def match_pairs(pred, gt, thr=0.5):
    """Same greedy one-to-one pairing as support_eval.match, but also returns which predictions matched."""
    pairs = sorted(((box_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    up, ug = set(), set()
    for v, i, j in pairs:
        if v <= thr:
            break
        if i not in up and j not in ug:
            up.add(i)
            ug.add(j)
    assert ug == match(pred, gt)
    return up, ug


def font(size, bold=False):
    for path, idx in (("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0),
                      ("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf", 0)):
        try:
            return ImageFont.truetype(path, size, index=idx)
        except Exception:
            continue
    return ImageFont.load_default()


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def edge_big(mask, S, width):
    """Outline of a label mask on the S-times-upscaled grid: boolean array (H*S, W*S), `width` px thick, outside-biased."""
    big = np.kron(mask, np.ones((S, S), bool))
    out = big.copy()
    for _ in range(width):
        p = np.pad(out, 1)
        out = out | p[2:, 1:-1] | p[:-2, 1:-1] | p[1:-1, 2:] | p[1:-1, :-2]
    return out & ~big


def upscale(img, S):
    return Image.fromarray(img).resize((img.shape[1] * S, img.shape[0] * S), Image.LANCZOS)


def paint(pil, mask, colour, halo=0):
    a = np.asarray(pil).copy()
    if halo:
        m = mask.copy()
        for _ in range(halo):
            p = np.pad(m, 1)
            m = m | p[2:, 1:-1] | p[:-2, 1:-1] | p[1:-1, 2:] | p[1:-1, :-2]
        a[m & ~mask] = (a[m & ~mask] * 0.35).astype(np.uint8)
    a[mask] = hexrgb(colour)
    return Image.fromarray(a)


def rect(d, b, S, colour, width):
    """Box with a thin dark halo so it reads on both pale and dark tissue."""
    x0, y0, x1, y1 = [v * S for v in b]
    d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(20, 18, 30), width=width + 2)
    d.rectangle([x0, y0, x1, y1], outline=hexrgb(colour), width=width)


def strip(pil, text, h=None, size=None, fg=PAPER, bg=INK, segs=None):
    """Append a bottom strip tag (outside the image so it never covers nuclei). segs = [(text, colour), ...]."""
    W, H = pil.size
    h = h or round(W * 0.085)
    size = size or round(h * 0.52)
    out = Image.new("RGB", (W, H + h), hexrgb(bg))
    out.paste(pil, (0, 0))
    d = ImageDraw.Draw(out)
    f = font(size, bold=True)
    segs = segs or [(text, fg)]
    total = sum(d.textlength(t, font=f) for t, _ in segs)
    x = (W - total) / 2
    for t, c in segs:
        d.text((x, H + h / 2), t, font=f, fill=hexrgb(c), anchor="lm")
        x += d.textlength(t, font=f)
    return out


def overlay_panel(cid, text, S=7, bw=4, tag=True, valid_override=None):
    """Crop upscaled S times with hit (green) / false-alarm (orange-red) boxes and missed GT outlines (yellow)."""
    img, lab, gids, gt_boxes = crop(cid)
    valid, boxes, _ = parse(text, lab.shape[0])
    up, ug = match_pairs(boxes, gt_boxes) if valid else (set(), set())
    pil = upscale(img, S)
    for j, g in enumerate(gids):
        if j not in ug:
            pil = paint(pil, edge_big(lab == g, S, bw), MISS, halo=1)
    d = ImageDraw.Draw(pil)
    for i, b in enumerate(boxes):  # false alarms first so hits stay on top
        if i not in up:
            rect(d, b, S, FA, bw)
    for i, b in enumerate(boxes):
        if i in up:
            rect(d, b, S, HIT, bw)
    counts = dict(valid=valid, found=len(up), false_alarms=len(boxes) - len(up), missed=len(gids) - len(ug), gt=len(gids))
    if tag:
        if not valid:
            pil = strip(pil, "no valid answer   |   missed %d" % len(gids))
        else:
            pil = strip(pil, "", segs=[("found %d" % counts["found"], HIT), ("   |   ", "#8a8798"),
                                       ("false alarms %d" % counts["false_alarms"], FA), ("   |   ", "#8a8798"),
                                       ("missed %d" % counts["missed"], MISS)])
    return pil, counts
