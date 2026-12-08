"""Part 3, PQ decomposition: does GRPO improve geometry (SQ) or only detection (RQ)? CPU only, existing outputs.

    cd <this folder> && /Users/conny/miniconda3/bin/python -E -B pq_decomposition.py
    -> results.json["part3_pq_decomposition"], fig3-pq-decomposition.png

PQ = SQ x RQ, pooled over the 64 validation crops (384 GT):
  SQ = mean mask IoU of matched pairs (geometry), RQ = TP / (TP + FP/2 + FN/2) (detection, = F1).
Greedy numbers use the official SAM2.1-tiny masks: per-crop sq/tp/fp/fn from completions.jsonl (pooled PQ, not the
per-crop mean the eval prints as mean_pq; both are reported). Per-nucleus IoUs come from the logged raw masks
(raw_best_gt_ids / raw_best_gt_ious); for the start and the Q3a arms they are checked against the resolved instance
maps (.npy). Oracle = GT box + point prompts into the same SAM (diag-oracle/oracle.json).
Box-level analogue: the k = 16 sampled answers, box IoU of matched pairs (no SAM).
"""
import collections
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from common import (COLOR, DATA, GREEDY, HERE, INK, INK2, MUTED, RUNS, SAMPLED_ARMS, SHORT, START_OF, box_iou, match_pairs,
                    load_crops, load_greedy, load_sampled, style_axes, update_results, verify_hit_counts)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K = 16
crops = load_crops()
crop_ids = [c["id"] for c in crops]
gid_lists = {c["id"]: [g["gid"] for g in c["gts"]] for c in crops}


def boot(per_crop, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.array([per_crop[c] for c in crop_ids], float)
    vals = [stat(arr[rng.integers(0, len(crop_ids), len(crop_ids))].sum(0)) for _ in range(n)]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def pooled(rows):
    tp = sum(r["tp"] for r in rows.values())
    fp = sum(r["fp"] for r in rows.values())
    fn = sum(r["fn"] for r in rows.values())
    miou = sum(r["sq"] * r["tp"] for r in rows.values())
    sq, rq = miou / tp, tp / (tp + 0.5 * fp + 0.5 * fn)
    return {"tp": tp, "fp": fp, "fn": fn, "pred": sum(r["pred_count"] for r in rows.values()), "sq": sq, "rq": rq,
            "pq_pooled": sq * rq, "pq_macro": float(np.mean([r["pq"] for r in rows.values()]))}


res = {}
# ------------------------------------------------------------------ 3a. greedy SQ x RQ
G = {name: load_greedy(name) for name in GREEDY}
table = {}
for name, rows in G.items():
    assert sorted(rows) == sorted(crop_ids)
    p = pooled(rows)
    s = pooled(G[("27B start" if name.startswith("27B") else "9B start")])
    p["d_pq_pooled"] = p["pq_pooled"] - s["pq_pooled"]
    p["d_ln_sq"], p["d_ln_rq"] = np.log(p["sq"] / s["sq"]), np.log(p["rq"] / s["rq"])
    tot = p["d_ln_sq"] + p["d_ln_rq"]
    p["share_of_change_from_sq"] = p["d_ln_sq"] / tot if abs(tot) > 1e-9 else None
    per_crop = {cid: (r["sq"] * r["tp"], r["tp"], r["fp"], r["fn"]) for cid, r in rows.items()}
    p["sq_ci95"] = boot(per_crop, lambda t: t[0] / t[1])
    p["rq_ci95"] = boot(per_crop, lambda t: t[1] / (t[1] + 0.5 * t[2] + 0.5 * t[3]))
    table[name] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in p.items()}
res["greedy_sq_rq"] = table

# paired-crop bootstrap of the change (arm - start) in SQ and RQ
deltas = {}
for name in GREEDY:
    st = "27B start" if name.startswith("27B") else "9B start"
    if name == st:
        continue
    per_crop = {cid: (G[name][cid]["sq"] * G[name][cid]["tp"], G[name][cid]["tp"], G[name][cid]["fp"], G[name][cid]["fn"],
                      G[st][cid]["sq"] * G[st][cid]["tp"], G[st][cid]["tp"], G[st][cid]["fp"], G[st][cid]["fn"]) for cid in crop_ids}
    deltas[name] = {
        "d_sq": round(table[name]["sq"] - table[st]["sq"], 4),
        "d_sq_ci95": boot(per_crop, lambda t: t[0] / t[1] - t[4] / t[5]),
        "d_rq": round(table[name]["rq"] - table[st]["rq"], 4),
        "d_rq_ci95": boot(per_crop, lambda t: t[1] / (t[1] + .5 * t[2] + .5 * t[3]) - t[5] / (t[5] + .5 * t[6] + .5 * t[7])),
        "d_pq_pooled": round(table[name]["pq_pooled"] - table[st]["pq_pooled"], 4),
        "d_pq_pooled_ci95": boot(per_crop, lambda t: t[0] / (t[1] + .5 * t[2] + .5 * t[3]) - t[4] / (t[5] + .5 * t[6] + .5 * t[7]))}
res["greedy_change_vs_start"] = deltas

# ------------------------------------------------------------------ 3b. gap to the oracle
oracle = json.load(open(RUNS / "diag-oracle" / "oracle.json"))
orc = {}
for seg in ("tiny", "large"):
    recs = {r["id"]: r for r in oracle[seg]["records"]}
    orc[seg] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in pooled(recs).items()}
gap = {}
for name in ["9B start", "cont. SFT@300", "GRPO-PQ@300", "GRPO-PQ+count@300", "GRPO-obj .25@300", "GRPO-PQ final(433)",
             "GRPO-PQ+count final(357)", "cont. SFT final(800)", "27B start", "27B GRPO-PQ@300", "27B GRPO-PQ final"]:
    t = table[name]
    lsq, lrq = np.log(orc["tiny"]["sq"] / t["sq"]), np.log(orc["tiny"]["rq"] / t["rq"])
    gap[name] = {"pq_gap": round(orc["tiny"]["pq_pooled"] - t["pq_pooled"], 4),
                 "share_of_log_gap_from_sq": round(float(lsq / (lsq + lrq)), 3),
                 "share_of_log_gap_from_rq": round(float(lrq / (lsq + lrq)), 3),
                 "pq_if_sq_were_oracle": round(orc["tiny"]["sq"] * t["rq"], 4),
                 "pq_if_rq_were_oracle": round(t["sq"] * orc["tiny"]["rq"], 4)}
res["oracle"] = {"note": "GT box + point prompts into SAM2.1 (diag-oracle/oracle.json), pooled over the 64 crops",
                 "tiny": orc["tiny"], "large": orc["large"], "gap_decomposition": gap}


# ------------------------------------------------------------------ 3c. paired geometry on the same nuclei
def per_nucleus_iou(name):
    """{(crop, gid): IoU of the best raw SAM mask whose best GT is gid} for matches (IoU > 0.5)."""
    out = {}
    for cid, r in G[name].items():
        for g, v in zip(r["raw_best_gt_ids"], r["raw_best_gt_ious"]):
            if g is not None and v is not None and v > 0.5:
                out[(cid, int(g))] = max(out.get((cid, int(g)), 0.0), float(v))
    return out


def exact_iou(run, stage):
    """Exact per-GT IoU from the resolved instance maps (.npy), when they are local (Q3a runs)."""
    rows = [json.loads(l) for l in open(RUNS / run / stage / "completions.jsonl")]
    val = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "validation.jsonl")}
    out = {}
    for r in rows:
        pred = np.load(RUNS / run / stage / Path(r["prediction_path"]).name)
        gt = np.array(Image.open(DATA / val[r["id"]]["mask_path"])).astype(np.int64)
        for g in np.unique(gt[gt > 0]):
            gm = gt == g
            ids, cnt = np.unique(pred[gm], return_counts=True)
            best = max([c / (gm.sum() + (pred == i).sum() - c) for i, c in zip(ids, cnt) if i != 0], default=0.0)
            if best > 0.5:
                out[(r["id"], int(g))] = float(best)
    return out


paired = {}
IOU = {name: per_nucleus_iou(name) for name in GREEDY}
for name in GREEDY:
    st = "27B start" if name.startswith("27B") else "9B start"
    if name == st:
        continue
    A, S = IOU[name], IOU[st]
    common = sorted(set(A) & set(S))
    dropped = sorted(set(S) - set(A))
    new = sorted(set(A) - set(S))
    per_crop = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for k in common:
        per_crop[k[0]][0] += A[k]
        per_crop[k[0]][1] += S[k]
        per_crop[k[0]][2] += 1
    pc = {cid: tuple(per_crop[cid]) for cid in crop_ids}
    paired[name] = {
        "n_common": len(common), "n_dropped": len(dropped), "n_new": len(new),
        "start_iou_common": round(float(np.mean([S[k] for k in common])), 4),
        "arm_iou_common": round(float(np.mean([A[k] for k in common])), 4),
        "paired_change_ci95": boot(pc, lambda t: (t[0] - t[1]) / t[2]),
        "start_iou_of_dropped": round(float(np.mean([S[k] for k in dropped])), 4) if dropped else None,
        "arm_iou_of_new": round(float(np.mean([A[k] for k in new])), 4) if new else None,
        "sq_raw_start_all": round(float(np.mean(list(S.values()))), 4), "sq_raw_arm_all": round(float(np.mean(list(A.values()))), 4)}
    paired[name]["paired_change"] = round(paired[name]["arm_iou_common"] - paired[name]["start_iou_common"], 4)
res["paired_geometry"] = {"note": "per-nucleus mask IoU on nuclei matched (IoU > 0.5) by BOTH the start and the arm; "
                          "'dropped' = matched only at the start, 'new' = matched only after training",
                          "by_policy": paired}
# exact check where instance maps exist
ex = {}
E_start = exact_iou("q3a-obj025-9b448c128", "before")
for name, (run, stage) in (("GRPO-obj .25@300", ("q3a-obj025-9b448c128", "after")),
                           ("GRPO-obj .5@300", ("q3a-obj050-9b448c128", "after")),
                           ("GRPO-obj .25@150", ("q3a-obj025-9b448c128", "evaluations/step-150"))):
    E = exact_iou(run, stage)
    common = sorted(set(E) & set(E_start))
    ex[name] = {"n_common": len(common), "start_iou_common": round(float(np.mean([E_start[k] for k in common])), 4),
                "arm_iou_common": round(float(np.mean([E[k] for k in common])), 4),
                "tp_exact": len(E), "sq_exact": round(float(np.mean(list(E.values()))), 4)}
ex["9B start"] = {"tp_exact": len(E_start), "sq_exact": round(float(np.mean(list(E_start.values()))), 4)}
res["paired_geometry"]["exact_instance_map_check"] = ex

# ------------------------------------------------------------------ 3d. box-level analogue from the k = 16 samples
box = {}
NEAR_SHAPE = ["too big (area x >= 1.5)", "too small (area x <= 0.67)", "right size, shifted"]
crop_gt = {c["id"]: c["gts"] for c in crops}
nucleus_hit_iou = {}
for arm in SAMPLED_ARMS:
    S = load_sampled(arm, crops)
    verify_hit_counts(arm, S, crops)
    tp = fp = fn = 0
    ious, logratio, offset = [], [], []
    near = collections.Counter()
    per_nuc = collections.defaultdict(list)
    per_crop = {}
    for c in crops:
        ctp = cfp = cfn = 0
        cious = 0.0
        for s in S[c["id"]]["samples"]:
            n = len(c["gts"])
            if not s["valid"]:
                fn += n
                cfn += n
                continue
            m = len(s["pairs"])
            tp += m
            fp += len(s["boxes_px"]) - m
            fn += n - m
            ctp += m
            cfp += len(s["boxes_px"]) - m
            cfn += n - m
            matched_p = {i for i, _, _ in s["pairs"]}
            for i, j, v in s["pairs"]:
                g, b = c["gts"][j]["box"], s["boxes_px"][i]
                ious.append(v)
                cious += v
                per_nuc[(c["id"], c["gts"][j]["gid"])].append(v)
                logratio.append(np.log(((b[2] - b[0]) * (b[3] - b[1])) / ((g[2] - g[0]) * (g[3] - g[1]))))
                offset.append(np.hypot((b[0] + b[2] - g[0] - g[2]) / 2, (b[1] + b[3] - g[1] - g[3]) / 2))
            # near-miss boxes: unmatched boxes whose best IoU with any unmatched GT is in (0.3, 0.5]
            hit_g = {j for _, j, _ in s["pairs"]}
            for i, b in enumerate(s["boxes_px"]):
                if i in matched_p:
                    continue
                cand = [(box_iou(b, g["box"]), j) for j, g in enumerate(c["gts"]) if j not in hit_g]
                if not cand:
                    continue
                v, j = max(cand)
                if 0.3 < v <= 0.5:
                    g = c["gts"][j]["box"]
                    r = ((b[2] - b[0]) * (b[3] - b[1])) / ((g[2] - g[0]) * (g[3] - g[1]))
                    near["too big (area x >= 1.5)" if r >= 1.5 else ("too small (area x <= 0.67)" if r <= 0.67 else "right size, shifted")] += 1
                    near["on a sliver"] += c["gts"][j]["sliver"]
                    near["on a touching nucleus"] += 0  # filled below from features
                    near["total"] += 1
        per_crop[c["id"]] = (cious, ctp, cfp, cfn)
    nucleus_hit_iou[arm] = {k: float(np.mean(v)) for k, v in per_nuc.items()}
    bsq, brq = float(np.mean(ious)), tp / (tp + 0.5 * fp + 0.5 * fn)
    box[arm] = {"box_sq": round(bsq, 4), "box_rq": round(brq, 4), "box_pq": round(bsq * brq, 4),
                "box_sq_ci95": boot(per_crop, lambda t: t[0] / t[1]),
                "tp": tp, "fp": fp, "fn": fn,
                "matched_box_area_ratio_geomean": round(float(np.exp(np.mean(logratio))), 4),
                "matched_centre_offset_px_median": round(float(np.median(offset)), 3),
                "near_miss_boxes": int(near["total"]),
                "near_miss_shape": {k: round(near[k] / near["total"], 3) for k in NEAR_SHAPE},
                "near_miss_on_sliver_share": round(near["on a sliver"] / near["total"], 3)}
pairs_box = {}
for arm, st in START_OF.items():
    A, S0 = nucleus_hit_iou[arm], nucleus_hit_iou[st]
    common = sorted(set(A) & set(S0))
    pc = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for k in common:
        pc[k[0]][0] += A[k]
        pc[k[0]][1] += S0[k]
        pc[k[0]][2] += 1
    pcd = {cid: tuple(pc[cid]) for cid in crop_ids}
    pairs_box[arm] = {"n_common": len(common), "start_mean_iou_when_hit": round(float(np.mean([S0[k] for k in common])), 4),
                      "arm_mean_iou_when_hit": round(float(np.mean([A[k] for k in common])), 4),
                      "paired_change": round(float(np.mean([A[k] - S0[k] for k in common])), 4),
                      "paired_change_ci95": boot(pcd, lambda t: (t[0] - t[1]) / t[2])}
res["sampled_box_level"] = {"note": "k = 16 sampled answers per crop; box IoU (no SAM); invalid answers count as "
                            "all-FN; near-miss box = unmatched box whose best IoU with an unmatched GT is 0.3-0.5",
                            "by_arm": box, "paired_iou_when_hit_vs_start": pairs_box}

# ------------------------------------------------------------------ 3f. systematic box-edge bias (sampled answers)
edge = {}
for arm in SAMPLED_ARMS:
    S = load_sampled(arm, crops)
    errs, tp_shift = [], {0.0: 0, 0.5: 0, 1.0: 0}
    for c in crops:
        gtb = [g["box"] for g in c["gts"]]
        for s in S[c["id"]]["samples"]:
            if not s["valid"]:
                continue
            for i, j, _ in s["pairs"]:
                b, g = s["boxes_px"][i], gtb[j]
                errs.append([b[0] - g[0], b[1] - g[1], b[2] - g[2], b[3] - g[3]])
            for d in tp_shift:   # what if every box's right and bottom edge moved out by d px (post hoc)?
                bb = [[b[0], b[1], min(b[2] + d, 128), min(b[3] + d, 128)] for b in s["boxes_px"]]
                tp_shift[d] += len(match_pairs(bb, gtb))
    e = np.array(errs)
    edge[arm] = {"mean_signed_error_px": {"x0": round(float(e[:, 0].mean()), 3), "y0": round(float(e[:, 1].mean()), 3),
                                          "x1": round(float(e[:, 2].mean()), 3), "y1": round(float(e[:, 3].mean()), 3)},
                 "mean_width_error_px": round(float((e[:, 2] - e[:, 0]).mean()), 3),
                 "mean_height_error_px": round(float((e[:, 3] - e[:, 1]).mean()), 3),
                 "box_tp_if_right_bottom_edges_moved_out": {f"+{d}px": v for d, v in tp_shift.items()}}
res["box_edge_bias"] = {"note": "matched pairs of the k = 16 samples; error = predicted minus GT edge in pixels (GT box "
                        "is half-open [x0, x1) as in the SFT targets); the what-if re-matches all boxes after a post-hoc "
                        "shift (box IoU, no SAM)", "by_arm": edge}

# ------------------------------------------------------------------ 3e. how much of the miss budget is a crop-edge artifact?
sliver = {(c["id"], g["gid"]) for c in crops for g in c["gts"] if g["sliver"]}
n_ns = sum(1 for c in crops for g in c["gts"] if not g["sliver"])
ign = {}
for name in ["9B start", "cont. SFT@300", "GRPO-PQ@300", "GRPO-PQ+count@300", "GRPO-obj .25@300", "cont. SFT final(800)",
             "GRPO-PQ final(433)", "GRPO-PQ+count final(357)", "27B start", "27B GRPO-PQ@300", "27B GRPO-PQ final"]:
    M = IOU[name]
    tp_ns = [v for k, v in M.items() if k not in sliver]
    fp = table[name]["fp"]                       # unchanged: conservative (no FP is forgiven)
    fn_ns = n_ns - len(tp_ns)
    sq_, rq_ = float(np.mean(tp_ns)), len(tp_ns) / (len(tp_ns) + 0.5 * fp + 0.5 * fn_ns)
    ign[name] = {"tp_non_sliver": len(tp_ns), "fn_non_sliver": fn_ns, "fp": fp, "sq": round(sq_, 4), "rq": round(rq_, 4),
                 "pq": round(sq_ * rq_, 4), "pq_official_pooled": table[name]["pq_pooled"],
                 "slivers_matched_raw": sum(1 for k in M if k in sliver)}
res["pq_with_slivers_ignored"] = {"note": "edge slivers (cut by the crop border, < 100 px visible; 58 of 384 GT) treated "
                                  "as don't-care: a missed sliver is not a FN, a matched sliver is not a TP; FP unchanged "
                                  "(conservative); per-nucleus matches from the raw SAM masks",
                                  "non_sliver_gt": n_ns, "by_policy": ign}
update_results("part3_pq_decomposition", res)

# ------------------------------------------------------------------ figure 3
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
fig.patch.set_facecolor("white")
ax = axes[0]
rq_grid = np.linspace(0.5, 1.0, 200)
for pq in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
    sq = pq / rq_grid
    ok = (sq >= 0.72) & (sq <= 0.82)
    ax.plot(rq_grid[ok], sq[ok], color="#e1e0d9", lw=0.8, zorder=1)
    x_lab, y_lab = pq / 0.7235, 0.7235          # where the iso-line meets the bottom edge
    if x_lab > 0.985:                            # otherwise label it near the top edge
        x_lab, y_lab = pq / 0.812, 0.812
    ax.text(x_lab + 0.004, y_lab, f"PQ {pq:.2f}", fontsize=6.5, color=MUTED, ha="left", va="bottom", clip_on=True)
POINTS = [("9B start", "s9-h1c128"), ("cont. SFT@300", "c2x"), ("GRPO-PQ@300", "g6x"), ("GRPO-PQ+count@300", "g8x"),
          ("GRPO-obj .25@300", "q3a-obj025"), ("GRPO-obj .5@300", "q3a-obj050"), ("27B start", "s27-h2c128"),
          ("27B GRPO-PQ@300", "g7")]
for name, key in POINTS:
    t = table[name]
    col = COLOR[key] if COLOR[key] != MUTED else "#52514e"
    mk = "s" if name.startswith("27B") else "o"
    ax.plot(t["rq"], t["sq"], mk, color=col, ms=8, mec="white", mew=1.5, zorder=3,
            label=f"{name}: PQ {t['pq_pooled']:.3f} (SQ {t['sq']:.3f} x RQ {t['rq']:.3f})")
    st = "27B start" if name.startswith("27B") else "9B start"
    if name != st:
        ax.annotate("", xy=(t["rq"], t["sq"]), xytext=(table[st]["rq"], table[st]["sq"]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1, alpha=0.7, shrinkA=5, shrinkB=5), zorder=2)
o = orc["tiny"]
ax.plot(o["rq"], o["sq"], "*", color=INK, ms=13, mec="white", mew=1, zorder=3,
        label=f"oracle, GT boxes into SAM: PQ {o['pq_pooled']:.3f} (SQ {o['sq']:.3f} x RQ {o['rq']:.3f})")
ax.set_xlim(0.55, 1.0)
ax.set_ylim(0.72, 0.82)
ax.set_xlabel("RQ = detection quality (F1 at mask IoU > 0.5)")
ax.set_ylabel("SQ = mean mask IoU of matched nuclei")
ax.set_title("a. Greedy eval (official SAM masks): all the room is to the right (detection)", fontsize=10, loc="left")
ax.legend(fontsize=6.8, frameon=False, loc="upper left")
style_axes(ax)
ax.xaxis.grid(True, color="#e1e0d9", linewidth=0.6)

ax = axes[1]
SHOW = ["cont. SFT@300", "GRPO-PQ@300", "GRPO-PQ+count@300", "GRPO-obj .25@300", "GRPO-obj .5@300",
        "cont. SFT final(800)", "GRPO-PQ final(433)", "GRPO-PQ+count final(357)", "27B GRPO-PQ@300", "27B GRPO-PQ final"]
key_of = {"cont. SFT": "c2x", "GRPO-PQ+count": "g8x", "GRPO-PQ": "g6x", "GRPO-obj .25": "q3a-obj025", "GRPO-obj .5": "q3a-obj050",
          "27B GRPO-PQ": "g7"}
yy = np.arange(len(SHOW))[::-1]
for y, name in zip(yy, SHOW):
    t = table[name]
    k = next(v for kk, v in key_of.items() if name.startswith(kk))
    # split the PQ change in proportion to the log contributions
    dpq = t["d_pq_pooled"]
    tot = t["d_ln_sq"] + t["d_ln_rq"]
    sq_part = dpq * t["d_ln_sq"] / tot if abs(tot) > 1e-9 else 0.0
    rq_part = dpq - sq_part
    ax.barh(y + 0.17, sq_part, 0.32, color="#86b6ef", zorder=2, label="from SQ (geometry)" if y == yy[0] else None)
    ax.barh(y - 0.17, rq_part, 0.32, color="#104281", zorder=2, label="from RQ (detection)" if y == yy[0] else None)
    pg = paired[name]["paired_change"]
    ax.text(0.071, y, f"{dpq:+.3f}  | same-nucleus IoU {pg:+.3f}", va="center", fontsize=7, color=INK2)
ax.axvline(0, color="#c3c2b7", lw=1)
ax.set_yticks(yy, SHOW, fontsize=7.5)
ax.set_xlim(-0.065, 0.14)
ax.set_xlabel("change in pooled PQ vs its start, split into SQ and RQ parts")
ax.set_title("b. Where each arm's PQ change comes from", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
style_axes(ax)
ax.yaxis.grid(False)
ax.xaxis.grid(True, color="#e1e0d9", linewidth=0.6)
fig.suptitle("PQ = SQ x RQ on 64 validation crops / 384 nuclei (greedy decoding, SAM2.1-tiny masks)", fontsize=11,
             color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(HERE / "fig3-pq-decomposition.png", dpi=160)

# ------------------------------------------------------------------ console summary
for name, t in table.items():
    print(f"{name:26s} TP {t['tp']:3d} FP {t['fp']:3d} FN {t['fn']:3d} pred {t['pred']:3d} SQ {t['sq']:.4f} RQ {t['rq']:.4f} "
          f"PQpooled {t['pq_pooled']:.4f} PQmacro {t['pq_macro']:.4f} dPQ {t['d_pq_pooled']:+.4f} share-SQ {t['share_of_change_from_sq']}")
for name, d in deltas.items():
    print(f"delta {name:26s} dSQ {d['d_sq']:+.4f} {d['d_sq_ci95']} dRQ {d['d_rq']:+.4f} {d['d_rq_ci95']} dPQ {d['d_pq_pooled']:+.4f} {d['d_pq_pooled_ci95']}")
print("oracle", orc)
for n, g in gap.items():
    print(f"gap {n:26s} {g}")
for n, p in paired.items():
    print(f"paired {n:26s} {p}")
print("exact check", ex)
for a, b in box.items():
    print(f"box {SHORT[a]:14s} {b}")
for a, b in pairs_box.items():
    print(f"box-paired {SHORT[a]:14s} {b}")
for n, d in ign.items():
    print(f"slivers ignored {n:26s} {d}")
for a, d in edge.items():
    print(f"edge bias {SHORT[a]:14s} {d}")
