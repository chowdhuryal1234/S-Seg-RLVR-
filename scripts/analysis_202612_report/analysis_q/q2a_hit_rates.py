"""Q2a: per-nucleus hit rate before vs after GRPO and its continued-SFT control (k sampled answers per crop).

    /Users/conny/miniconda3/bin/python q2a_hit_rates.py RESULTS_DIR  ->  q2a.json, fig-q2a-transitions.png

RESULTS_DIR holds one folder per arm (support_eval.py outputs; pull without weights). Each nucleus gets a hit count
c in 0..k per arm. Prediction from the mechanism: GRPO raises c only where the start had 0 < c < k; nuclei with c = 0
at the start stay at 0. The control (continued SFT) is the comparison for "is this GRPO-specific?".
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "q2a-results"
PAIRS = {  # arm -> its start
    "g6x": "s9-h1c128", "g8x": "s9-h1c128", "c2x": "s9-h1c128",
    "g7": "s27-h2c128",
}
LABEL = {"s9-h1c128": "9B start (H1@128)", "g6x": "9B GRPO-PQ", "g8x": "9B GRPO-PQ+count", "c2x": "9B continued SFT",
         "s27-h2c128": "27B start (H2@128)", "g7": "27B GRPO-PQ"}


def load(arm):
    path = ROOT / arm / "tiles.jsonl"
    if not path.exists():
        return None
    out, k, objects, invalid = {}, None, [], 0
    for line in open(path):
        t = json.loads(line)
        k = t["samples"]
        objects += t["objects"]
        invalid += t["invalid"]
        for gid, c, s in zip(t["gids"], t["hit_counts"], [g in t["slivers"] for g in t["gids"]]):
            out[(t["id"], gid)] = (c, s)
    return {"counts": out, "k": k, "objects_per_sample": float(np.mean(objects)), "invalid": invalid}


def bin_of(c, k):
    return 0 if c == 0 else 4 if c == k else 1 if c <= k // 4 else 2 if c <= k // 2 else 3


BINS = ["never", "rare", "sometimes", "often", "always"]
arms = {a: load(a) for a in LABEL}
result = {}
for a, d in arms.items():
    if d:
        c = np.array([v[0] for v in d["counts"].values()])
        result[a] = {"nuclei": len(c), "k": d["k"], "per_sample_recall": float(c.mean() / d["k"]),
                     "union_recall": float((c > 0).mean()), "never": float((c == 0).mean()),
                     "always": float((c == d["k"]).mean()), "objects_per_sample": d["objects_per_sample"],
                     "invalid_samples": d["invalid"]}
transitions = {}
for a, s in PAIRS.items():
    if not (arms.get(a) and arms.get(s)):
        continue
    A, S, k = arms[a]["counts"], arms[s]["counts"], arms[a]["k"]
    keys = sorted(set(A) & set(S))
    M = np.zeros((5, 5), int)
    gain_by_start = {b: [] for b in BINS}
    for key in keys:
        bs, ba = bin_of(S[key][0], k), bin_of(A[key][0], k)
        M[bs, ba] += 1
        gain_by_start[BINS[bs]].append((A[key][0] - S[key][0]) / k)
    transitions[a] = {"matrix_rows_start_cols_after": M.tolist(), "bins": BINS,
                      "mean_hit_rate_change_by_start_bin": {b: (float(np.mean(v)) if v else None, len(v))
                                                            for b, v in gain_by_start.items()},
                      "never_to_found": int(M[0, 1:].sum()), "never_at_start": int(M[0].sum())}
(HERE / "q2a.json").write_text(json.dumps({"arms": result, "transitions": transitions}, indent=1))

for a, r in result.items():
    print(f"{LABEL[a]:22s} per-sample recall {r['per_sample_recall']:.3f}  union@{r['k']} {r['union_recall']:.3f}  "
          f"never {r['never']:.3f}  always {r['always']:.3f}  boxes/sample {r['objects_per_sample']:.2f}  invalid {r['invalid_samples']}")
for a, t in transitions.items():
    print(f"\n{LABEL[a]} vs {LABEL[PAIRS[a]]}: never-hit at start {t['never_at_start']}, of which found after {t['never_to_found']}")
    for b, (m, n) in t["mean_hit_rate_change_by_start_bin"].items():
        print(f"  start {b:9s} n={n:3d}  mean change in hit rate {m:+.3f}" if m is not None else f"  start {b:9s} n=0")

if transitions:
    fig, axes = plt.subplots(1, len(transitions), figsize=(4 * len(transitions), 3.6), squeeze=False, sharey=True)
    for ax, (a, t) in zip(axes[0], transitions.items()):
        xs = [b for b in BINS if t["mean_hit_rate_change_by_start_bin"][b][0] is not None]
        ax.bar(xs, [t["mean_hit_rate_change_by_start_bin"][b][0] for b in xs],
               color=["grey" if b == "never" else "tab:blue" for b in xs])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(f"{LABEL[a]}\nvs its start", fontsize=9)
        ax.set_xlabel("how often the START hit this nucleus", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0][0].set_ylabel("change in hit rate (after - start)")
    fig.tight_layout()
    fig.savefig(HERE / "fig-q2a-transitions.png", dpi=150)


# ---- extra checks: invalid-free recall, lost vs gained support, crop-bootstrap CIs (paired, same crops)
def tiles(arm):
    return {t["id"]: t for t in map(json.loads, open(ROOT / arm / "tiles.jsonl"))}


def crop_stats(T):
    """per crop: (gt, gt_no_sliver, sum hit counts, union hits, union hits no sliver, valid samples, matched on valid)"""
    out = {}
    for cid, t in T.items():
        c = np.array(t["hit_counts"])
        ns = np.array([g not in t["slivers"] for g in t["gids"]])
        out[cid] = (len(c), int(ns.sum()), int(c.sum()), int((c > 0).sum()), int(((c > 0) & ns).sum()),
                    t["samples"] - t["invalid"], int(c.sum()))
    return out


rng = np.random.default_rng(0)
extra = {}
print("\nextra checks (95% CI from 2000 crop bootstraps, paired on the same 64 crops)")
for a, s in PAIRS.items():
    if not (arms.get(a) and arms.get(s)):
        continue
    TA, TS = tiles(a), tiles(s)
    ids = sorted(set(TA) & set(TS))
    A, S = crop_stats(TA), crop_stats(TS)
    k = arms[a]["k"]

    def metrics(sel):
        out = {}
        for name, X in (("after", A), ("start", S)):
            gt = sum(X[i][0] for i in sel); gtn = sum(X[i][1] for i in sel)
            out[name] = {"per_sample": sum(X[i][2] for i in sel) / (gt * k),
                         "per_valid_sample": sum(X[i][6] for i in sel) / sum(X[i][0] * X[i][5] for i in sel),
                         "union": sum(X[i][3] for i in sel) / gt,
                         "union_no_sliver": sum(X[i][4] for i in sel) / gtn}
        return {m: out["after"][m] - out["start"][m] for m in out["after"]}, out

    point, levels = metrics(ids)
    boots = [metrics(list(rng.choice(ids, len(ids))))[0] for _ in range(2000)]
    ci = {m: [float(np.percentile([b[m] for b in boots], q)) for q in (2.5, 97.5)] for m in point}
    lost = gained = 0
    for cid in ids:
        for ca, cs in zip(TA[cid]["hit_counts"], TS[cid]["hit_counts"]):
            lost += cs > 0 and ca == 0
            gained += cs == 0 and ca > 0
    extra[a] = {"levels": levels, "delta": point, "ci95": ci, "support_lost": int(lost), "support_gained": int(gained)}
    print(f"{LABEL[a]} - {LABEL[s]}: support lost {lost}, gained {gained} (net {gained - lost:+d} of 384)")
    for m in point:
        print(f"  d {m:17s} {point[m]:+.3f}  [{ci[m][0]:+.3f}, {ci[m][1]:+.3f}]   "
              f"({levels['start'][m]:.3f} -> {levels['after'][m]:.3f})")
d = json.loads((HERE / "q2a.json").read_text())
d["extra"] = extra
(HERE / "q2a.json").write_text(json.dumps(d, indent=1))
