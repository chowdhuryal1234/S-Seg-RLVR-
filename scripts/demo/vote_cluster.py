"""Box voting for the demo's SFT+voting mode: copies of the analysis code, kept byte-for-byte in the function bodies.

Purpose
  demo_segment.py --samples K --vote-bar M clusters the boxes of K sampled answers exactly as the 2026-11-26 voting
  analysis did, so the demo's voted answer is the analysed one. Sources (local analysis notes, outside Git):
    iou_matrix, cluster  voting_threshold.py
    fused_point          sam_check.py
CLI
  none (imported by demo_segment.py). test_demo_geometry.py checks that the function sources equal the originals
  and that they give identical clusters on random box sets.
Inputs / outputs
  cluster(sample_boxes): one list of [x0, y0, x1, y1] pixel boxes per sample (an invalid sample = empty list) ->
  clusters in seed order, each {"votes", "box" (median of members), "members" (indices into the flattened,
  sample-major box list), "seed"}. fused_point(box, points): median of the members' points, clipped into the box.
Limitations
  Greedy vote-NMS at box IoU > 0.5 with at most one box per sample per cluster; a cluster's votes count samples, not
  boxes. The vote bar M is applied by the caller.
"""
import numpy as np

IOU = 0.5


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


def fused_point(box, pts):
    x, y = np.median(np.asarray(pts, float), 0)
    eps = 1e-3
    return [float(min(max(x, box[0]), box[2] - eps)), float(min(max(y, box[1]), box[3] - eps))]
