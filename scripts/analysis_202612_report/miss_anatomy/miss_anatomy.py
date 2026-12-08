"""Part 1, anatomy of a miss: which GT nuclei does the policy never find, and why? CPU only, existing outputs.

    cd <this folder> && /Users/conny/miniconda3/bin/python -E -B miss_anatomy.py
    -> results.json["part1_miss_anatomy"], nuclei.csv (one row per GT nucleus), fig1-miss-anatomy.png

Inputs: the 64 MoNuSeg validation crops (384 GT nuclei) and the k = 16, T = 1 sampled answers of 8 policies
(paper-1119/analysis/q2a-results/<arm>/samples.jsonl). Hit = box IoU > 0.5, one-to-one, as in support_eval.py
(no SAM); re-scoring reproduces every arm's tiles.jsonl hit counts exactly (asserted). "Never hit" = 0 of 16 samples.
Greedy miss budget uses the official SAM2.1-tiny masks of the greedy evaluations (per-nucleus IoU from the logged raw
masks, which agree with the resolved instance maps on 382-384 of 384 nuclei where both exist).
CIs: 2000 crop bootstraps (seed 0), paired on the same crops; regressions use crop-clustered standard errors.
"""
import json
import math
import warnings

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import ndimage
from scipy.stats import rankdata

from common import (CAP, COLOR, GREEDY, HERE, INK, INK2, MUTED, OUTCOMES, SAMPLED_ARMS, SHORT, START_OF, box_iou, load_crops,
                    load_greedy, load_sampled, nucleus_features, nucleus_outcomes, style_axes, update_results,
                    verify_hit_counts)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
K = 16
ARMS = list(SAMPLED_ARMS)
NINE = ["s9-h1c128", "c2x", "g6x", "g8x", "q3a-obj025", "q3a-obj050"]
FIG_ARMS = ["s9-h1c128", "c2x", "g6x", "g8x", "q3a-obj025"]
rng_ids = None

crops = load_crops()
df = pd.DataFrame(nucleus_features(crops))
keys = list(zip(df.crop, df.gid))
sampled, outcomes = {}, {}
for arm in ARMS:
    sampled[arm] = load_sampled(arm, crops)
    cnt = verify_hit_counts(arm, sampled[arm], crops)
    df["c_" + arm] = [cnt[k] for k in keys]
    # per nucleus: outcome counts over the 16 samples and the best IoU any sample reached
    oc = {k: {o: 0 for o in OUTCOMES} for k in keys}
    best = {k: 0.0 for k in keys}
    for c in crops:
        for s in sampled[arm][c["id"]]["samples"]:
            outs, bests = nucleus_outcomes(s, c["gts"])
            for g, o, b in zip(c["gts"], outs, bests):
                oc[(c["id"], g["gid"])][o] += 1
                best[(c["id"], g["gid"])] = max(best[(c["id"], g["gid"])], b)
    outcomes[arm] = oc
    df["best_" + arm] = [best[k] for k in keys]
    df["near_" + arm] = [oc[k]["near miss"] for k in keys]
    df["attempt_" + arm] = [oc[k]["near miss"] + oc[k]["hit"] for k in keys]  # box with IoU > 0.3
assert len(df) == 384 and int(df.crop_gt.groupby(df.crop).first().sum()) == 384
df["never_start9"] = df["c_s9-h1c128"] == 0
df.to_csv(HERE / "nuclei.csv", index=False, float_format="%.4f")
crop_ids = sorted(df.crop.unique())
by_crop = {cid: idx.values for cid, idx in df.groupby("crop").groups.items()}


def boot_ci(stat, n=2000, seed=0):
    """Paired crop bootstrap of stat(index array) -> [lo, hi]."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(crop_ids), len(crop_ids))
        idx = np.concatenate([by_crop[crop_ids[i]] for i in pick])
        v = stat(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


res = {"n_nuclei": len(df), "n_crops": len(crop_ids), "k": K,
       "type_definition": "sliver = cut by the crop edge and < 100 px visible (support_eval rule); cut = cut by the "
                          "crop edge, >= 100 px visible; interior = whole nucleus inside the crop",
       "type_counts": df.type.value_counts().to_dict(),
       "visible_fraction_median_by_type": df.groupby("type").vis_frac.median().round(3).to_dict()}

# ------------------------------------------------------------------ 1a. never-hit composition by type, with CIs
comp = {}
for arm in ARMS:
    nev = df["c_" + arm] == 0
    comp[arm] = {"never_total": int(nev.sum()), "never_rate": round(float(nev.mean()), 4),
                 "never_by_type": {t: int((nev & (df.type == t)).sum()) for t in ("sliver", "cut", "interior")},
                 "never_rate_by_type": {t: round(float(nev[df.type == t].mean()), 4) for t in ("sliver", "cut", "interior")}}
res["never_hit_by_type"] = comp
deltas = {}
for arm in ["c2x", "g6x", "g8x", "q3a-obj025", "q3a-obj050", "g7"]:
    s = START_OF[arm]
    deltas[arm] = {}
    for t in ("sliver", "cut", "interior", "all"):
        sel = (df.type == t).values if t != "all" else np.ones(len(df), bool)
        a, b = (df["c_" + arm].values == 0), (df["c_" + s].values == 0)
        point = float(a[sel].mean() - b[sel].mean())
        ci = boot_ci(lambda idx: a[idx][sel[idx]].mean() - b[idx][sel[idx]].mean() if sel[idx].any() else None)
        deltas[arm][t] = {"delta_never_rate": round(point, 4), "ci95": ci}
res["never_rate_change_vs_start"] = deltas


# ------------------------------------------------------------------ 1b. per-feature bins
def q4(x):
    e = np.quantile(x, [0.25, 0.5, 0.75])
    return pd.cut(x, [-np.inf, *e, np.inf], labels=["Q1", "Q2", "Q3", "Q4"]), [round(float(v), 3) for v in e]


df["size_bin"], size_edges = q4(df.area)
df["contrast_bin"], contrast_edges = q4(df.contrast)
df["elong_bin"], elong_edges = q4(df.elongation.fillna(12))
df["vis_bin"] = pd.cut(df.vis_frac, [0, .25, .5, .75, .999, 1.01], labels=["<25%", "25-50%", "50-75%", "75-99.9%", "whole"])
df["crowd_bin"] = pd.cut(df.nn_boundary.fillna(999), [0, 1.5, 5, 15, np.inf],
                         labels=["touching (<=1.5px)", "1.5-5px", "5-15px", ">15px or alone"])
df["density_bin"] = pd.cut(df.crop_gt, [0, 4, 6, 7, 8], labels=["1-4", "5-6", "7", "8"])
df["vert_bin"] = pd.cut(df.row, [-1, 1 / 3, 2 / 3, 2], labels=["top third", "middle", "bottom third"])
df["horiz_bin"] = pd.cut(df.col, [-1, 1 / 3, 2 / 3, 2], labels=["left third", "middle", "right third"])
df["order_bin"] = pd.cut(df.target_rank_norm, [-1, 1 / 3, 2 / 3, 2], labels=["first third", "middle", "last third"])
df["within20_bin"] = df.n_within20.clip(upper=1).map({0: "0 others", 1: ">=1 other"})
BIN_FEATURES = {"type": "nucleus type", "size_bin": f"area quartile (edges {size_edges} px)",
                "vis_bin": "share of the nucleus inside the crop", "crowd_bin": "gap to the nearest other nucleus",
                "within20_bin": "other nucleus centroids within 20 px", "contrast_bin":
                f"stain contrast quartile, hematoxylin inside minus 4 px ring (edges {contrast_edges})",
                "density_bin": "GT nuclei in the crop", "vert_bin": "vertical position (centroid)",
                "horiz_bin": "horizontal position (centroid)", "order_bin": "position in the SFT target order",
                "elong_bin": f"elongation quartile (edges {elong_edges})"}
bins = {}
for feat, desc in BIN_FEATURES.items():
    bins[feat] = {"description": desc, "all": {}, "non_sliver": {}}
    for scope, sub in (("all", df), ("non_sliver", df[~df.sliver])):
        for b, g in sub.groupby(feat, observed=True):
            bins[feat][scope][str(b)] = {"n": int(len(g)),
                                         "never_rate": {a: round(float((g["c_" + a] == 0).mean()), 4) for a in ARMS},
                                         "per_sample_hit_rate": {a: round(float(g["c_" + a].mean() / K), 4) for a in ARMS}}
res["bins"] = bins


# ------------------------------------------------------------------ 1c. univariate AUC (oriented: > 0.5 = the "hard" side)
def auc(score, y):
    r = rankdata(score)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


ORIENT = {"log_area": -1, "vis_frac": -1, "edge_dist": -1, "nn_boundary": -1, "n_touching": 1, "contrast": -1,
          "h_in": -1, "crop_gt": 1, "row": 1, "col": 1, "target_rank_norm": 1, "elongation": 1}
HARD_SIDE = {"log_area": "smaller", "vis_frac": "less visible", "edge_dist": "closer to the crop edge",
             "nn_boundary": "closer to a neighbour", "n_touching": "more touching neighbours", "contrast": "paler (less contrast)",
             "h_in": "less hematoxylin", "crop_gt": "denser crop", "row": "lower in the crop", "col": "further right",
             "target_rank_norm": "later in the target order", "elongation": "more elongated"}
res["auc_never_hit"] = {"note": "P(feature of a never-hit nucleus is on the hard side of a found one); 0.5 = no signal",
                        "hard_side": HARD_SIDE,
                        "by_arm": {a: {f: round(auc(o * df[f].fillna(df[f].max() if o < 0 else 0).values,
                                                    (df["c_" + a] == 0).values), 3) for f, o in ORIENT.items()}
                                   for a in ARMS}}

# ------------------------------------------------------------------ 1d. multivariable models
df["log_vis"] = np.log(df.vis_frac)
df["log_elong"] = np.log(df.elongation.fillna(12).clip(upper=12))
df["touch"] = df.touching.astype(float)
PRED = ["log_area", "log_vis", "touch", "contrast", "crop_gt", "row", "col", "log_elong"]
Z = df[PRED].astype(float).copy()
scale = {}
for c in PRED:
    if c != "touch":
        scale[c] = (float(Z[c].mean()), float(Z[c].std()))
        Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
X = sm.add_constant(Z)
src_dummies = pd.get_dummies(df.source, drop_first=True).astype(float)


def fit(y, Xm, binomial_k=None):
    endog = np.column_stack([y, binomial_k - y]) if binomial_k else y
    return sm.GLM(endog, Xm, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": df.crop_index})


models = {"predictors": {"log_area": "log visible area, per SD", "log_vis": "log share of the nucleus inside the crop, per SD",
                         "touch": "touches another nucleus (gap <= 1.5 px), 0/1", "contrast": "stain contrast, per SD",
                         "crop_gt": "GT nuclei in the crop, per SD", "row": "vertical position (down), per SD",
                         "col": "horizontal position (right), per SD", "log_elong": "log elongation, per SD"},
          "never_hit_logit": {}, "per_sample_hit_binomial": {}}
for arm in ARMS:
    y = (df["c_" + arm] == 0).astype(float).values
    m = fit(y, X)
    ci = m.conf_int()
    p = m.predict(X)
    # leave-one-source-image-out AUC (4 source images = 4 folds)
    cv = np.zeros(len(df))
    for s in df.source.unique():
        tr = (df.source != s).values
        mm = sm.GLM(y[tr], X[tr], family=sm.families.Binomial()).fit()
        cv[~tr] = mm.predict(X[~tr])
    mfe = fit(y, pd.concat([X, src_dummies], axis=1))
    models["never_hit_logit"][arm] = {
        "events": int(y.sum()),
        "odds_ratio": {c: round(float(np.exp(m.params[c])), 3) for c in PRED},
        "or_ci95": {c: [round(float(np.exp(ci.loc[c, 0])), 3), round(float(np.exp(ci.loc[c, 1])), 3)] for c in PRED},
        "p": {c: round(float(m.pvalues[c]), 4) for c in PRED},
        "auc_in_sample": round(auc(p.values, y.astype(bool)), 3),
        "auc_leave_one_image_out": round(auc(cv, y.astype(bool)), 3),
        "with_source_image_fixed_effects_or": {c: round(float(np.exp(mfe.params[c])), 3) for c in PRED}}
    mb = fit(df["c_" + arm].values.astype(float), X, binomial_k=K)
    cib = mb.conf_int()
    models["per_sample_hit_binomial"][arm] = {
        "odds_ratio": {c: round(float(np.exp(mb.params[c])), 3) for c in PRED},
        "or_ci95": {c: [round(float(np.exp(cib.loc[c, 0])), 3), round(float(np.exp(cib.loc[c, 1])), 3)] for c in PRED}}
models["note"] = ("GLM binomial, crop-clustered SEs (64 clusters). Invalid samples count as misses in the per-sample "
                  "model, as in tiles.jsonl. 4 source images only: leave-one-image-out AUC is the honest number.")
res["models"] = models

# ------------------------------------------------------------------ 1e. closest attempt on never-hit nuclei
closest = {}
for arm in ARMS:
    nev = df["c_" + arm] == 0
    out = {}
    for t in ("all", "sliver", "cut", "interior"):
        sel = nev & ((df.type == t) if t != "all" else True)
        b = df.loc[sel, "best_" + arm]
        out[t] = {"n": int(sel.sum()), "no overlapping box (IoU<=0.1)": int((b <= 0.1).sum()),
                  "loose (0.1-0.3)": int(((b > 0.1) & (b <= 0.3)).sum()), "near miss (0.3-0.5)": int((b > 0.3).sum())}
    closest[arm] = out
res["closest_attempt_on_never_hit"] = {"note": "best box IoU any of the 16 samples reached with a never-hit nucleus",
                                       "by_arm": closest}

# ------------------------------------------------------------------ 1f. nucleus-sample outcome shares
shares = {}
for arm in ARMS:
    tot = {o: 0 for o in OUTCOMES}
    by_type = {t: {o: 0 for o in OUTCOMES} for t in ("sliver", "cut", "interior")}
    for k, t in zip(keys, df.type):
        for o, v in outcomes[arm][k].items():
            tot[o] += v
            by_type[t][o] += v
    n = sum(tot.values())
    nv = n - tot["invalid answer"]
    shares[arm] = {"all": {o: round(v / n, 4) for o, v in tot.items()},
                   "valid_answers_only": {o: round(v / nv, 4) for o, v in tot.items() if o != "invalid answer"},
                   "by_type": {t: {o: round(v / sum(d.values()), 4) for o, v in d.items()} for t, d in by_type.items()}}
res["nucleus_sample_outcomes"] = {"note": "share of the 384 x 16 (nucleus, sample) pairs; definitions in common.nucleus_outcomes",
                                  "by_arm": shares}
# where does the per-sample gain come from? (arm - start) per outcome
res["outcome_shift_vs_start"] = {a: {o: round(shares[a]["all"][o] - shares[START_OF[a]]["all"][o], 4) for o in OUTCOMES}
                                 for a in START_OF}

# ------------------------------------------------------------------ 1g. transitions, lost / gained
SB = [("never 0", 0, 0), ("rare 1-3", 1, 3), ("sometimes 4-8", 4, 8), ("often 9-15", 9, 15), ("always 16", 16, 16)]
trans, lostgained = {}, {}
FEATS_DESC = ["area", "vis_frac", "contrast", "nn_boundary", "crop_gt", "row"]
for arm, s in START_OF.items():
    cs, ca = df["c_" + s], df["c_" + arm]
    t = {}
    for name, lo, hi in SB:
        sel = (cs >= lo) & (cs <= hi)
        t[name] = {"n": int(sel.sum()), "mean_hit_rate_start": round(float(cs[sel].mean() / K), 4),
                   "mean_hit_rate_after": round(float(ca[sel].mean() / K), 4),
                   "never_after": int((ca[sel] == 0).sum()),
                   "attempt_rate_start": round(float(df.loc[sel, "attempt_" + s].mean() / K), 4),
                   "attempt_rate_after": round(float(df.loc[sel, "attempt_" + arm].mean() / K), 4)}
    trans[arm] = t
    lost, gained = (cs > 0) & (ca == 0), (cs == 0) & (ca > 0)
    kept_rare = (cs >= 1) & (cs <= 5) & (ca > 0)
    lost_rare = (cs >= 1) & (cs <= 5) & (ca == 0)
    still_never = (cs == 0) & (ca == 0)
    lostgained[arm] = {
        "lost": int(lost.sum()), "gained": int(gained.sum()),
        "lost_by_type": df[lost].type.value_counts().to_dict(), "gained_by_type": df[gained].type.value_counts().to_dict(),
        "lost_start_hit_counts": {int(k): int(v) for k, v in cs[lost].value_counts().sort_index().items()},
        "gained_after_hit_counts": {int(k): int(v) for k, v in ca[gained].value_counts().sort_index().items()},
        "medians": {grp: {f: round(float(df.loc[sel, f].median()), 3) for f in FEATS_DESC} | {"n": int(sel.sum())}
                    for grp, sel in (("lost (start 1-5 hits)", lost_rare), ("kept (start 1-5 hits)", kept_rare),
                                     ("gained", gained), ("still never", still_never))},
        "touching_share": {grp: round(float(df.loc[sel, "touch"].mean()), 3) for grp, sel in
                           (("lost (start 1-5 hits)", lost_rare), ("kept (start 1-5 hits)", kept_rare),
                            ("gained", gained), ("still never", still_never))},
        # do lost nuclei still get attempted (box IoU > 0.3) after training, or are they abandoned?
        "lost_attempt_rate_start": round(float(df.loc[lost, "attempt_" + s].mean() / K), 4),
        "lost_attempt_rate_after": round(float(df.loc[lost, "attempt_" + arm].mean() / K), 4),
        "lost_near_miss_rate_start": round(float(df.loc[lost, "near_" + s].mean() / K), 4),
        "lost_near_miss_rate_after": round(float(df.loc[lost, "near_" + arm].mean() / K), 4),
        "lost_best_iou_after": {"no box near it (<=0.1)": int((df.loc[lost, "best_" + arm] <= 0.1).sum()),
                                "loose (0.1-0.3)": int(((df.loc[lost, "best_" + arm] > 0.1) & (df.loc[lost, "best_" + arm] <= 0.3)).sum()),
                                "near miss (0.3-0.5)": int((df.loc[lost, "best_" + arm] > 0.3).sum())}}
res["transitions_vs_start"] = {"bins": "start hit count of 16", "attempt": "share of samples with a box of IoU > 0.3 "
                               "(hit or near miss) on the nucleus", "by_arm": trans}
res["lost_gained"] = lostgained

# ------------------------------------------------------------------ 1h. the hard core
core9 = np.all([df["c_" + a] == 0 for a in NINE], axis=0)
core_all = np.all([df["c_" + a] == 0 for a in ARMS], axis=0)
res["hard_core"] = {
    "never_hit_by_any_9B_policy (6 x 16 = 96 samples)": {"n": int(core9.sum()), "by_type": df[core9].type.value_counts().to_dict()},
    "never_hit_by_any_policy (8 x 16 = 128 samples)": {"n": int(core_all.sum()), "by_type": df[core_all].type.value_counts().to_dict(),
                                                       "interior_members": df[core_all & (df.type == "interior")][
                                                           ["crop", "gid", "area", "contrast", "nn_boundary", "crop_gt"]].round(3).to_dict("records")},
    "union_over_9B_policies_recall": round(float(1 - core9.mean()), 4),
    "union_over_all_policies_recall": round(float(1 - core_all.mean()), 4)}


# ------------------------------------------------------------------ 1i. greedy miss budget (official SAM masks)
def greedy_matched(name):
    """Set of (crop, gid) matched by the greedy answer: raw SAM mask IoU > 0.5 with its best GT."""
    rows = load_greedy(name)
    out, tp_official = set(), 0
    for cid, r in rows.items():
        tp_official += r["tp"]
        for g, v in zip(r["raw_best_gt_ids"], r["raw_best_gt_ious"]):
            if g is not None and v is not None and v > 0.5:
                out.add((cid, int(g)))
    return out, tp_official


budget = {}
for name in ["9B start", "cont. SFT@300", "GRPO-PQ@300", "GRPO-PQ+count@300", "GRPO-obj .25@300", "cont. SFT final(800)",
             "GRPO-PQ final(433)", "GRPO-PQ+count final(357)", "27B start", "27B GRPO-PQ@300", "27B GRPO-PQ final"]:
    matched, tp_off = greedy_matched(name)
    hit = np.array([k in matched for k in keys])
    start = "s27-h2c128" if name.startswith("27B") else "s9-h1c128"
    sup = df["c_" + start].values
    supcls = np.where(sup == 0, "never at k=16", np.where(sup <= 3, "rare 1-3", "4+"))
    fn = ~hit
    budget[name] = {"tp_raw_mask": int(hit.sum()), "tp_official": tp_off, "fn": int(fn.sum()),
                    "fn_by_type": {t: int((fn & (df.type == t).values).sum()) for t in ("sliver", "cut", "interior")},
                    "fn_by_start_support": {c: int((fn & (supcls == c)).sum()) for c in ("never at k=16", "rare 1-3", "4+")},
                    "fn_type_x_support": {f"{t} / {c}": int((fn & (df.type == t).values & (supcls == c)).sum())
                                          for t in ("sliver", "cut", "interior") for c in ("never at k=16", "rare 1-3", "4+")},
                    "recall_by_type": {t: round(float(hit[(df.type == t).values].mean()), 4) for t in ("sliver", "cut", "interior")}}
res["greedy_miss_budget"] = {"note": "greedy (official eval) misses of each policy, split by nucleus type and by how often "
                             "the START policy's 16 samples hit that nucleus; matching = raw SAM mask IoU > 0.5",
                             "by_policy": budget}

# ------------------------------------------------------------------ 1j. touching nuclei: missed because one box covers two?
partners = {}
for c in crops:
    m = c["mask"]
    for g in c["gts"]:
        d = ndimage.distance_transform_edt(m != g["gid"])
        partners[(c["id"], g["gid"])] = [o for o in c["gts"] if o["gid"] != g["gid"] and d[m == o["gid"]].min() <= 1.5]
merged = {}
for arm in ARMS:
    n_ts = hit_ = miss_ = merged_ = 0
    for c in crops:
        for j, g in enumerate(c["gts"]):
            P = partners[(c["id"], g["gid"])]
            if not P:
                continue
            unions = [[min(g["box"][0], o["box"][0]), min(g["box"][1], o["box"][1]),
                       max(g["box"][2], o["box"][2]), max(g["box"][3], o["box"][3])] for o in P]
            for s in sampled[arm][c["id"]]["samples"]:
                if not s["valid"]:
                    continue
                n_ts += 1
                if j in {jj for _, jj, _ in s["pairs"]}:
                    hit_ += 1
                    continue
                miss_ += 1
                merged_ += any(box_iou(b, u) > 0.5 for b in s["boxes_px"] for u in unions)
    merged[arm] = {"touching_nucleus_valid_samples": n_ts, "hit_rate": round(hit_ / n_ts, 4), "misses": miss_,
                   "misses_with_a_merged_box": merged_, "merged_share_of_misses": round(merged_ / miss_, 4)}
res["touching_merged_boxes"] = {"note": "nuclei touching another (gap <= 1.5 px, n = 76). A miss is 'merged' when some box "
                                "has IoU > 0.5 with the union box of the nucleus and a touching neighbour (two drawn as one)",
                                "by_arm": merged}
update_results("part1_miss_anatomy", res)

# ------------------------------------------------------------------ figure 1
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
fig.patch.set_facecolor("white")
# (a) never-hit rate by nucleus type
ax = axes[0, 0]
types = [("interior", "whole nucleus\ninside the crop"), ("cut", "cut by the crop edge\n(>= 100 px visible)"),
         ("sliver", "edge sliver\n(< 100 px visible)")]
w = 0.16
for i, a in enumerate(FIG_ARMS):
    vals = [comp[a]["never_rate_by_type"][t] for t, _ in types]
    xs = np.arange(3) + (i - 2) * w
    ax.bar(xs, vals, w * 0.9, color=COLOR[a], label=SHORT[a], zorder=2)
    if a in ("s9-h1c128", "g6x"):
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.012, f"{v:.0%}", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.set_xticks(np.arange(3), [f"{lab}\nn = {res['type_counts'][t]}" for t, lab in types], fontsize=8)
ax.set_ylabel("never hit in 16 samples")
ax.set_ylim(0, 0.92)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_title("a. Who is never found: mostly pieces cut by the crop edge", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="upper left", title="9B policy (k = 16, T = 1)", title_fontsize=7.5)
style_axes(ax)

# (b) what makes a non-sliver nucleus hard (start vs GRPO-PQ vs continued SFT)
ax = axes[0, 1]
ns = df[~df.sliver]
groups = [("touching", ns.touch == 1), ("not\ntouching", ns.touch == 0),
          ("pale", ns.contrast < ns.contrast.median()), ("dark", ns.contrast >= ns.contrast.median()),
          ("small", ns.area < ns.area.median()), ("large", ns.area >= ns.area.median())]
arms_b = ["s9-h1c128", "c2x", "g6x", "g8x"]
w = 0.19
for i, a in enumerate(arms_b):
    vals = [float((ns.loc[sel, "c_" + a] == 0).mean()) for _, sel in groups]
    ax.bar(np.arange(len(groups)) + (i - 1.5) * w, vals, w * 0.9, color=COLOR[a], label=SHORT[a], zorder=2)
    if a == "s9-h1c128":
        for x, v in zip(np.arange(len(groups)) + (i - 1.5) * w, vals):
            ax.text(x, v + 0.008, f"{v:.0%}", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.set_xticks(np.arange(len(groups)), [f"{g}\nn = {int(sel.sum())}" for g, sel in groups], fontsize=7)
for xline in (1.5, 3.5):
    ax.axvline(xline, color="#e1e0d9", lw=0.8)
for xc, cap in ((0.5, "gap to a neighbour\n(touching = <= 1.5 px)"), (2.5, "stain contrast\n(split at the median)"),
                (4.5, "visible area\n(split at the median)")):
    ax.text(xc, 0.478, cap, ha="center", va="top", fontsize=7, color=INK2)
ax.set_ylim(0, 0.49)
ax.set_ylabel("never hit in 16 samples")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_title("b. Non-sliver nuclei (n = 326): glued to a neighbour, pale, small", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))
style_axes(ax)

# (c) closest attempt on never-hit nuclei
ax = axes[1, 0]
cats = [("near miss (0.3-0.5)", "#256abf", "near miss: a box IoU 0.3-0.5"), ("loose (0.1-0.3)", "#86b6ef", "loose box: IoU 0.1-0.3"),
        ("no overlapping box (IoU<=0.1)", "#c3c2b7", "no box near it (IoU <= 0.1)")]
arms_c = ["s9-h1c128", "c2x", "g6x", "g8x", "q3a-obj025", "s27-h2c128", "g7"]
XLAB = {"s9-h1c128": "9B\nstart", "c2x": "cont.\nSFT", "g6x": "GRPO-\nPQ", "g8x": "GRPO-\nPQ+count",
        "q3a-obj025": "GRPO-\nobj .25", "s27-h2c128": "27B\nstart", "g7": "27B\nGRPO-PQ"}
xs = np.arange(len(arms_c)) + np.array([0, 0, 0, 0, 0, 0.6, 0.6])
bottom = np.zeros(len(arms_c))
for key_, col, lab in cats:
    vals = np.array([closest[a]["all"][key_] for a in arms_c], float)
    ax.bar(xs, vals, 0.6, bottom=bottom, color=col, label=lab, zorder=2, edgecolor="white", linewidth=1)
    for x, b0, v in zip(xs, bottom, vals):
        if v >= 9:
            ax.text(x, b0 + v / 2, f"{int(v)}", ha="center", va="center", fontsize=7, color="white" if col != "#c3c2b7" else INK)
    bottom += vals
for x, tot in zip(xs, bottom):
    ax.text(x, tot + 1.5, f"{int(tot)}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(xs, [XLAB[a] for a in arms_c], fontsize=7.5)
ax.set_ylabel("never-hit nuclei (of 384)")
ax.set_ylim(0, 150)
ax.set_title("c. Never-hit nuclei: closest any of 16 samples came", fontsize=10, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="upper left")
style_axes(ax)

# (d) where each (nucleus, sample) pair ends up
ax = axes[1, 1]
ocols = {"hit": "#104281", "near miss": "#256abf", "loose box": "#5598e7", "inside a neighbour's box": "#86b6ef",
         "no box": "#c3c2b7", "invalid answer": MUTED}
bottom = np.zeros(len(arms_c))
for o in OUTCOMES:
    vals = np.array([shares[a]["all"][o] for a in arms_c])
    ax.bar(xs, vals, 0.6, bottom=bottom, color=ocols[o], label=o, zorder=2, edgecolor="white", linewidth=1)
    for x, b0, v in zip(xs, bottom, vals):
        if v >= 0.06:
            ax.text(x, b0 + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=6.5,
                    color="white" if o not in ("no box", "inside a neighbour's box") else INK)
    bottom += vals
ax.set_xticks(xs, [XLAB[a] for a in arms_c], fontsize=7.5)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_ylabel("share of (nucleus, sample) pairs")
ax.set_title("d. What one sample does with one nucleus", fontsize=10, loc="left")
ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
style_axes(ax)
fig.suptitle("Anatomy of a miss: 64 MoNuSeg validation crops, 384 nuclei, 16 answers per crop at T = 1 "
             "(hit = box IoU > 0.5)", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(HERE / "fig1-miss-anatomy.png", dpi=160)

# ------------------------------------------------------------------ console summary
print("type counts", res["type_counts"], "| visible fraction median", res["visible_fraction_median_by_type"])
for a in ARMS:
    print(f"{SHORT[a]:14s} never {comp[a]['never_total']:3d} ({comp[a]['never_rate']:.3f}) by type {comp[a]['never_by_type']}"
          f"  closest: {closest[a]['all']}")
for a in ARMS:
    m = models["never_hit_logit"][a]
    print(f"{SHORT[a]:14s} never-hit OR: " + ", ".join(f"{c} {m['odds_ratio'][c]:.2f} [{m['or_ci95'][c][0]:.2f},{m['or_ci95'][c][1]:.2f}]"
                                                      for c in PRED) + f" | AUC {m['auc_in_sample']} / LOIO {m['auc_leave_one_image_out']}")
for a in ARMS:
    print(f"{SHORT[a]:14s} outcomes " + ", ".join(f"{o} {v:.3f}" for o, v in shares[a]["all"].items()))
for a, d in res["outcome_shift_vs_start"].items():
    print(f"{SHORT[a]:14s} shift vs start " + ", ".join(f"{o} {v:+.3f}" for o, v in d.items()))
for a, t in trans.items():
    print(f"{SHORT[a]:14s} " + " | ".join(f"{k}: n {v['n']} {v['mean_hit_rate_start']:.2f}->{v['mean_hit_rate_after']:.2f} "
                                          f"never-after {v['never_after']} attempt {v['attempt_rate_start']:.2f}->{v['attempt_rate_after']:.2f}"
                                          for k, v in t.items()))
for a, d in deltas.items():
    print(f"{SHORT[a]:14s} d never-rate vs start: " + ", ".join(f"{t} {v['delta_never_rate']:+.3f} {v['ci95']}" for t, v in d.items()))
print(json.dumps(res["hard_core"], indent=1, default=str)[:1500])
for n, b in budget.items():
    print(f"{n:26s} TP raw {b['tp_raw_mask']} (official {b['tp_official']}) FN {b['fn']} by type {b['fn_by_type']} by start support {b['fn_by_start_support']}")
for a, d in merged.items():
    print(f"{SHORT[a]:14s} touching nuclei: {d}")
for a, d in lostgained.items():
    print(f"{SHORT[a]:14s} lost {d['lost']} attempt {d['lost_attempt_rate_start']:.3f}->{d['lost_attempt_rate_after']:.3f} "
          f"near {d['lost_near_miss_rate_start']:.3f}->{d['lost_near_miss_rate_after']:.3f} best-after {d['lost_best_iou_after']} | gained {d['gained']}")
for a in ARMS:
    print(f"{SHORT[a]:14s} valid-only outcomes " + ", ".join(f"{o} {v:.3f}" for o, v in shares[a]["valid_answers_only"].items()))
