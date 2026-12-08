"""Part 2, order and stopping: in what order are objects listed, do misses pile up late in the list, and do answers
stop early on dense crops? CPU only, existing outputs.

    cd <this folder> && /Users/conny/miniconda3/bin/python -E -B order_stopping.py
    -> results.json["part2_order_stopping"], fig2-order-count.png

SFT target order (nucleus_rl/sft_data.py::instance_prompt_objects): after the D4 transform the targets are re-derived
from the transformed mask and sorted by (top-edge row y0, left-edge column x0, point row, point column, id), i.e. a
raster scan by the box's top edge. Validation crops are not augmented, so the target order of a crop is that scan.
An answer "follows the target order" if its boxes' (y0, x0) in pixels (1000-frame / 7.8125) never step backwards.
Up/down symmetry argument: D4 training and tissue have no preferred orientation, so with no order effect the bottom of
a crop is not harder than the top; a bottom deficit in a raster-ordered output is the signature of an order effect.
"""
import collections

import matplotlib
import numpy as np
from scipy.stats import kendalltau

from common import (CAP, COLOR, CROP, HERE, INK, INK2, MUTED, SAMPLED_ARMS, SHORT, load_crops, load_greedy,
                    load_sampled, parse_answer, style_axes, update_results, verify_hit_counts)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

K = 16
CROP_THIRD = CROP / 3
ARMS = list(SAMPLED_ARMS)
crops = load_crops()
cmap = {c["id"]: c for c in crops}
crop_ids = [c["id"] for c in crops]
sampled = {}
for arm in ARMS:
    sampled[arm] = load_sampled(arm, crops)
    verify_hit_counts(arm, sampled[arm], crops)


def boot(per_crop, stat, n=2000, seed=0):
    """per_crop: {crop_id: tuple of additive counts}; stat(summed tuple) -> value. Returns [lo, hi]."""
    rng = np.random.default_rng(seed)
    arr = np.array([per_crop[c] for c in crop_ids], float)
    vals = [stat(arr[rng.integers(0, len(crop_ids), len(crop_ids))].sum(0)) for _ in range(n)]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def order_stats(answers):
    """answers: list of object lists (1000-frame (box, point)). Order compliance on answers with >= 2 objects."""
    n = raster = y_nd = cy_nd = x_nd = area_desc = 0
    taus, backsteps = [], []
    for objs in answers:
        if len(objs) < 2:
            continue
        n += 1
        y0 = [round(b[1] * 0.128) for b, _ in objs]
        x0 = [round(b[0] * 0.128) for b, _ in objs]
        keys = list(zip(y0, x0))
        raster += keys == sorted(keys)
        y_nd += all(a <= b for a, b in zip(y0, y0[1:]))
        cy = [(b[1] + b[3]) / 2 for b, _ in objs]
        cy_nd += all(a <= b for a, b in zip(cy, cy[1:]))
        x_nd += all(a <= b for a, b in zip(x0, x0[1:]))
        ar = [(b[2] - b[0]) * (b[3] - b[1]) for b, _ in objs]
        area_desc += all(a >= b for a, b in zip(ar, ar[1:]))
        if len(set(y0)) > 1:
            taus.append(kendalltau(range(len(y0)), y0).statistic)
        if keys != sorted(keys):
            backsteps.append(max(max(0, a - b) for a, b in zip(y0, y0[1:])))
    return {"answers_with_2plus_objects": n, "follows_target_order_(y0,x0)": round(raster / n, 4),
            "y0_never_decreases": round(y_nd / n, 4), "centre_y_never_decreases": round(cy_nd / n, 4),
            "x0_never_decreases": round(x_nd / n, 4), "area_never_increases": round(area_desc / n, 4),
            "mean_kendall_tau_index_vs_y0": round(float(np.mean(taus)), 4),
            "median_largest_y0_backstep_px_when_out_of_order": float(np.median(backsteps)) if backsteps else None}


res = {"target_order_rule": "sorted by (y0, x0, point_y, point_x, id) after D4 (sft_data.instance_prompt_objects)"}

# ------------------------------------------------------------------ 2a. emission order
order = {"sampled_k16": {}, "greedy": {}}
for arm in ARMS:
    answers = [s["objects"] for c in crops for s in sampled[arm][c["id"]]["samples"] if s["valid"]]
    order["sampled_k16"][arm] = order_stats(answers)
GREEDY_SHOW = ["9B start", "cont. SFT@300", "GRPO-PQ@300", "GRPO-PQ+count@300", "GRPO-obj .25@300", "GRPO-obj .5@300",
               "cont. SFT final(800)", "GRPO-PQ final(433)", "GRPO-PQ+count final(357)", "27B start", "27B GRPO-PQ@300",
               "27B GRPO-PQ final"]
greedy_parsed = {}
for name in GREEDY_SHOW:
    rows = load_greedy(name)
    parsed = {}
    for cid in crop_ids:
        ok, objs, _ = parse_answer(rows[cid]["text"])
        assert ok == rows[cid]["format_valid"], (name, cid)
        parsed[cid] = objs if ok else []
    greedy_parsed[name] = parsed
    order["greedy"][name] = order_stats(list(parsed.values()))
res["emission_order"] = order

# ------------------------------------------------------------------ 2b. do misses concentrate late in the list?
late = {}
for arm in ARMS:
    by_rank_dense = collections.defaultdict(lambda: [0, 0])
    by_third = collections.defaultdict(lambda: [0, 0])
    per_crop_pos = {}   # crop -> (top hits, top n, bottom hits, bottom n, left hits, left n, right hits, right n)
    per_crop_ht = {}    # crop -> (misses above first-emitted box, misses below last-emitted box)
    prec_idx = collections.defaultdict(lambda: [0, 0])
    for c in crops:
        n = len(c["gts"])
        pos = np.zeros(8)
        ht = np.zeros(2)
        for s in sampled[arm][c["id"]]["samples"]:
            if not s["valid"]:
                continue
            hit = {j for _, j, _ in s["pairs"]}
            mp = {i for i, _, _ in s["pairs"]}
            for i in range(len(s["boxes_px"])):
                prec_idx[i][0] += i in mp
                prec_idx[i][1] += 1
            cys = [(b[1] + b[3]) / 2 for b in s["boxes_px"]]
            for j, g in enumerate(c["gts"]):
                h = j in hit
                third = "first" if g["target_rank"] < n / 3 else ("last" if g["target_rank"] >= 2 * n / 3 else "middle")
                by_third[third][0] += h
                by_third[third][1] += 1
                if n >= 7:
                    by_rank_dense[g["target_rank"]][0] += h
                    by_rank_dense[g["target_rank"]][1] += 1
                if g["sliver"]:
                    continue
                cx, cy = g["centroid"]
                if cy < CROP_THIRD:
                    pos[0] += h; pos[1] += 1
                elif cy >= 2 * CROP_THIRD:
                    pos[2] += h; pos[3] += 1
                if cx < CROP_THIRD:
                    pos[4] += h; pos[5] += 1
                elif cx >= 2 * CROP_THIRD:
                    pos[6] += h; pos[7] += 1
                if not h and cys:
                    ht[0] += cy < cys[0]
                    ht[1] += cy > cys[-1]
        per_crop_pos[c["id"]] = tuple(pos)
        per_crop_ht[c["id"]] = tuple(ht)
    P = np.array([per_crop_pos[c] for c in crop_ids]).sum(0)
    H = np.array([per_crop_ht[c] for c in crop_ids]).sum(0)
    late[arm] = {
        "hit_rate_by_target_order_third": {k: round(v[0] / v[1], 4) for k, v in by_third.items()},
        "hit_rate_by_target_rank_dense_crops_7_8": {int(k): round(v[0] / v[1], 4) for k, v in sorted(by_rank_dense.items())},
        "non_sliver_hit_rate": {"top third": round(P[0] / P[1], 4), "bottom third": round(P[2] / P[3], 4),
                                "left third": round(P[4] / P[5], 4), "right third": round(P[6] / P[7], 4)},
        "bottom_minus_top": round(P[2] / P[3] - P[0] / P[1], 4),
        "bottom_minus_top_ci95": boot(per_crop_pos, lambda t: t[2] / t[3] - t[0] / t[1]),
        "right_minus_left": round(P[6] / P[7] - P[4] / P[5], 4),
        "right_minus_left_ci95": boot(per_crop_pos, lambda t: t[6] / t[7] - t[4] / t[5]),
        "non_sliver_misses_above_first_box": int(H[0]), "non_sliver_misses_below_last_box": int(H[1]),
        "below_over_above_ratio": round(H[1] / H[0], 3),
        "below_over_above_ci95": boot(per_crop_ht, lambda t: t[1] / t[0] if t[0] else None),
        "precision_by_emission_index": {int(i + 1): round(v[0] / v[1], 3) for i, v in sorted(prec_idx.items())},
        "boxes_at_each_index": {int(i + 1): int(v[1]) for i, v in sorted(prec_idx.items())}}
res["misses_vs_list_position"] = late
res["misses_vs_list_position_note"] = ("non-sliver nuclei only for the top/bottom and head/tail tests; 'above first box' "
                                       "= missed nucleus whose centroid is above the centre of the FIRST emitted box, "
                                       "'below last box' = below the centre of the LAST emitted box; both are equal in "
                                       "expectation without an order effect (up/down symmetry)")

# ------------------------------------------------------------------ 2c. stopping and counting
count = {"sampled_k16": {}, "greedy": {}}
for arm in ARMS:
    by_n = collections.defaultdict(lambda: collections.Counter())
    per_crop = {}
    for c in crops:
        n = len(c["gts"])
        nb_list = []
        for s in sampled[arm][c["id"]]["samples"]:
            d = by_n[n]
            d["samples"] += 1
            if s["reason"] and s["reason"].startswith("over cap"):
                d["over_cap_invalid"] += 1
            if not s["valid"]:
                d["invalid"] += 1
                continue
            nb = len(s["boxes_px"])
            tp = len(s["pairs"])
            nb_list.append(nb)
            d["valid"] += 1
            d["boxes"] += nb
            d["tp"] += tp
            d["fp"] += nb - tp
            d["fewer_boxes_than_gt"] += nb < n
            d["more_boxes_than_gt"] += nb > n
            d["exactly_cap_8"] += nb == CAP
        per_crop[c["id"]] = (n, sum(1 for g in c["gts"] if not g["sliver"]), float(np.mean(nb_list)) if nb_list else np.nan)
    table = {}
    for n in sorted(by_n):
        d = by_n[n]
        v = max(d["valid"], 1)
        table[n] = {"crops": sum(1 for c in crops if len(c["gts"]) == n), "valid_samples": d["valid"],
                    "boxes_per_valid": round(d["boxes"] / v, 3), "tp_per_valid": round(d["tp"] / v, 3),
                    "fp_per_valid": round(d["fp"] / v, 3), "boxes_minus_gt": round(d["boxes"] / v - n, 3),
                    "share_fewer_boxes_than_gt": round(d["fewer_boxes_than_gt"] / v, 3),
                    "share_more_boxes_than_gt": round(d["more_boxes_than_gt"] / v, 3),
                    "share_exactly_8": round(d["exactly_cap_8"] / v, 3),
                    "over_cap_invalid": d["over_cap_invalid"], "invalid": d["invalid"]}
    xs = np.array([per_crop[c][0] for c in crop_ids], float)
    xns = np.array([per_crop[c][1] for c in crop_ids], float)
    ys = np.array([per_crop[c][2] for c in crop_ids], float)
    ok = np.isfinite(ys)
    slope, icpt = np.polyfit(xs[ok], ys[ok], 1)
    slope_ns = np.polyfit(xns[ok], ys[ok], 1)[0]
    rng = np.random.default_rng(0)
    bs = []
    idx_ok = np.where(ok)[0]
    for _ in range(2000):
        pick = idx_ok[rng.integers(0, len(idx_ok), len(idx_ok))]
        if np.ptp(xs[pick]) > 0:
            bs.append(np.polyfit(xs[pick], ys[pick], 1)[0])
    tot = collections.Counter()
    for d in by_n.values():
        tot.update(d)
    count["sampled_k16"][arm] = {
        "by_gt_count": table, "slope_boxes_per_extra_nucleus": round(float(slope), 3),
        "slope_ci95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
        "intercept": round(float(icpt), 3), "slope_vs_non_sliver_count": round(float(slope_ns), 3),
        "share_valid_at_exactly_8": round(tot["exactly_cap_8"] / tot["valid"], 4),
        "share_valid_at_8_when_gt_is_8": table.get(8, {}).get("share_exactly_8"),
        "over_cap_invalid_answers": tot["over_cap_invalid"], "all_invalid_answers": tot["invalid"],
        "answers": tot["samples"]}
for name in GREEDY_SHOW:
    by_n = collections.defaultdict(list)
    pts = []
    for cid in crop_ids:
        n = len(cmap[cid]["gts"])
        nb = len(greedy_parsed[name][cid])
        by_n[n].append(nb)
        pts.append((n, nb))
    pts = np.array(pts, float)
    count["greedy"][name] = {"boxes_by_gt_count": {int(n): round(float(np.mean(v)), 3) for n, v in sorted(by_n.items())},
                             "slope_boxes_per_extra_nucleus": round(float(np.polyfit(pts[:, 0], pts[:, 1], 1)[0]), 3),
                             "answers_at_exactly_8": int((pts[:, 1] == CAP).sum()),
                             "crops_with_fewer_boxes_than_gt": int((pts[:, 1] < pts[:, 0]).sum()),
                             "crops_with_more_boxes_than_gt": int((pts[:, 1] > pts[:, 0]).sum())}
res["stopping_and_counting"] = count
res["gt_count_histogram"] = {int(n): sum(1 for c in crops if len(c["gts"]) == n) for n in range(1, 9)}
DENSITY_BINS = {"1-4": (1, 4), "5-6": (5, 6), "7": (7, 7), "8": (8, 8)}
res["by_density_bin"] = {}
for arm in ARMS:
    t = count["sampled_k16"][arm]["by_gt_count"]
    res["by_density_bin"][arm] = {}
    for b, (lo, hi) in DENSITY_BINS.items():
        ns_ = [n for n in t if lo <= n <= hi]
        v = sum(t[n]["valid_samples"] for n in ns_)
        res["by_density_bin"][arm][b] = {
            "crops": sum(t[n]["crops"] for n in ns_),
            "mean_gt": round(sum(n * t[n]["crops"] for n in ns_) / sum(t[n]["crops"] for n in ns_), 3),
            "tp_per_valid": round(sum(t[n]["tp_per_valid"] * t[n]["valid_samples"] for n in ns_) / v, 3),
            "fp_per_valid": round(sum(t[n]["fp_per_valid"] * t[n]["valid_samples"] for n in ns_) / v, 3),
            "boxes_per_valid": round(sum(t[n]["boxes_per_valid"] * t[n]["valid_samples"] for n in ns_) / v, 3)}
update_results("part2_order_stopping", res)

# ------------------------------------------------------------------ figure 2
FIG = ["s9-h1c128", "c2x", "g6x", "g8x", "q3a-obj025"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
fig.patch.set_facecolor("white")
ax = axes[0]
ns = np.arange(1, 9)
ax.plot([1, 8], [1, 8], color="#c3c2b7", lw=1.2, zorder=1)
ax.text(7.6, 7.75, "boxes = nuclei", fontsize=7.5, color=INK2, ha="right", va="bottom")
for a in FIG:
    t = count["sampled_k16"][a]["by_gt_count"]
    ys = [t[n]["boxes_per_valid"] for n in ns]
    ax.plot(ns, ys, color=COLOR[a], lw=2, marker="o", ms=4.5, mec="white", mew=1, label=f"{SHORT[a]} (slope {count['sampled_k16'][a]['slope_boxes_per_extra_nucleus']:.2f})", zorder=3)
ax.set_xticks(ns, [f"{n}\n({res['gt_count_histogram'][n]})" for n in ns], fontsize=8)
ax.set_xlabel("GT nuclei in the crop (number of crops)")
ax.set_ylabel("boxes per valid answer (mean of 16 samples)")
ax.set_ylim(0, 8.6)
ax.set_title("a. The box count barely follows the nucleus count", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="upper left")
style_axes(ax)

ax = axes[1]
ARMB = ["s9-h1c128", "c2x", "g6x", "g8x"]
DB = list(res["by_density_bin"]["s9-h1c128"])
w = 0.2
for i, a in enumerate(ARMB):
    tp = np.array([res["by_density_bin"][a][b]["tp_per_valid"] for b in DB])
    fp = np.array([res["by_density_bin"][a][b]["fp_per_valid"] for b in DB])
    x = np.arange(len(DB)) + (i - 1.5) * w
    ax.bar(x, tp, w * 0.88, color=COLOR[a], zorder=2, label=SHORT[a])
    ax.bar(x, fp, w * 0.88, bottom=tp, color=COLOR[a], alpha=0.32, zorder=2)
    for xx, t_, f_ in zip(x, tp, fp):
        ax.text(xx, t_ + f_ + 0.08, f"{f_:.1f}", ha="center", va="bottom", fontsize=6, color=INK2)
for j, b in enumerate(DB):
    gt = res["by_density_bin"]["s9-h1c128"][b]["mean_gt"]
    ax.plot([j - 0.42, j + 0.42], [gt, gt], color=INK, lw=1.2, zorder=4)
ax.set_xticks(np.arange(len(DB)), [f"{b} nuclei\n({res['by_density_bin']['s9-h1c128'][b]['crops']} crops)" for b in DB], fontsize=8)
ax.set_ylabel("boxes per valid answer: TP (solid) + FP (light)")
ax.set_ylim(0, 10.6)
ax.set_title("b. Extra boxes are false positives; GRPO cuts them everywhere", fontsize=10, loc="left")
ax.text(0.01, 0.985, "solid = true positives, light = false positives; black line = mean GT nuclei;\nnumber on top = false positives per answer", transform=ax.transAxes,
        fontsize=7, color=INK2, va="top")
ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=2)
style_axes(ax)

ax = axes[2]
ARM3 = ["s9-h1c128", "c2x", "g6x", "g8x", "q3a-obj025", "q3a-obj050", "s27-h2c128", "g7"]
ylab = {"s9-h1c128": "9B start", "c2x": "9B cont. SFT", "g6x": "9B GRPO-PQ", "g8x": "9B GRPO-PQ+count",
        "q3a-obj025": "9B GRPO-obj .25", "q3a-obj050": "9B GRPO-obj .5", "s27-h2c128": "27B start", "g7": "27B GRPO-PQ"}
yy = np.arange(len(ARM3))[::-1]
for y, a in zip(yy, ARM3):
    v, (lo, hi) = late[a]["bottom_minus_top"], late[a]["bottom_minus_top_ci95"]
    ax.plot([lo, hi], [y, y], color=COLOR[a] if COLOR[a] != MUTED else "#52514e", lw=2, solid_capstyle="round", zorder=2)
    ax.plot([v], [y], "o", color=COLOR[a] if COLOR[a] != MUTED else "#52514e", ms=7, mec="white", mew=1.5, zorder=3)
    ax.text(0.205, y, f"{v:+.3f}", va="center", fontsize=7.5, color=INK2)
ax.axvline(0, color="#c3c2b7", lw=1)
ax.set_yticks(yy, [ylab[a] for a in ARM3], fontsize=8)
ax.set_xlim(-0.25, 0.25)
ax.set_xlabel("hit rate, bottom third minus top third (non-sliver nuclei)")
ax.set_title("c. Is the end of the list (bottom) missed more? 95% CI", fontsize=10, loc="left")
ax.xaxis.grid(True, color="#e1e0d9", linewidth=0.6)
ax.yaxis.grid(False)
style_axes(ax)
ax.yaxis.grid(False)
fig.suptitle("Order and stopping: 16 answers per crop at T = 1 on 64 validation crops (hit = box IoU > 0.5)",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(HERE / "fig2-order-count.png", dpi=160)

# ------------------------------------------------------------------ console summary
for k in ("sampled_k16", "greedy"):
    for a, d in order[k].items():
        print(f"order {k:11s} {a:24s} n {d['answers_with_2plus_objects']:4d} target-order {d['follows_target_order_(y0,x0)']:.3f} "
              f"y0-nondecr {d['y0_never_decreases']:.3f} cy {d['centre_y_never_decreases']:.3f} x0 {d['x0_never_decreases']:.3f} "
              f"area-desc {d['area_never_increases']:.3f} tau {d['mean_kendall_tau_index_vs_y0']:.3f} backstep {d['median_largest_y0_backstep_px_when_out_of_order']}")
for a, d in late.items():
    print(f"late {SHORT[a]:14s} thirds {d['hit_rate_by_target_order_third']} | non-sliver {d['non_sliver_hit_rate']} "
          f"| b-t {d['bottom_minus_top']:+.3f} {d['bottom_minus_top_ci95']} r-l {d['right_minus_left']:+.3f} {d['right_minus_left_ci95']} "
          f"| below/above {d['non_sliver_misses_below_last_box']}/{d['non_sliver_misses_above_first_box']} = {d['below_over_above_ratio']} {d['below_over_above_ci95']}")
    print(f"     dense by rank {d['hit_rate_by_target_rank_dense_crops_7_8']}  precision by index {d['precision_by_emission_index']}")
for a, d in count["sampled_k16"].items():
    print(f"count {SHORT[a]:14s} slope {d['slope_boxes_per_extra_nucleus']} {d['slope_ci95']} (non-sliver {d['slope_vs_non_sliver_count']}) "
          f"at-8 {d['share_valid_at_exactly_8']} at-8|gt8 {d['share_valid_at_8_when_gt_is_8']} over-cap {d['over_cap_invalid_answers']}/{d['answers']}")
    print("      " + " ".join(f"n{n}: {v['boxes_per_valid']:.2f}b {v['tp_per_valid']:.2f}tp {v['fp_per_valid']:.2f}fp fewer {v['share_fewer_boxes_than_gt']:.2f}"
                              for n, v in d["by_gt_count"].items()))
for a, d in count["greedy"].items():
    print(f"greedy {a:26s} slope {d['slope_boxes_per_extra_nucleus']} boxes by n {d['boxes_by_gt_count']} at-8 {d['answers_at_exactly_8']} "
          f"fewer {d['crops_with_fewer_boxes_than_gt']} more {d['crops_with_more_boxes_than_gt']}")
