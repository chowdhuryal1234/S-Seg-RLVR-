"""Evidence ledger for the Dec 2026 final talk. Read-only on every source; writes computed.json next to this file.
Validation data only (64 crops, 384 nuclei). No test data, no network.
    /Users/conny/miniconda3/bin/python build_ledger.py
"""
import csv, json, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RLVR = Path("/Users/conny/Desktop/RLVR")
RUNS = RLVR / "S-Seg-RLVR-/runs/grpo_20261020"
NOTES = RLVR / "local-notes"
Q2A = NOTES / "paper-1119/analysis/q2a-results"
FABLE = NOTES / "fable-baseline-20261201"
DATA = RLVR / "S-Seg-RLVR-/data/monuseg_official30_grpo_v1"
out = {}

def jl(p): return [json.loads(l) for l in open(p)]
def recs(key):
    if key == "oracle": return json.load(open(RUNS / "diag-oracle/oracle.json"))["tiny"]["records"]
    if key == "fable": return jl(FABLE / "scores/greedy/per_crop.jsonl")
    return jl(RUNS / key / "completions.jsonl")

GREEDY = [
 ("9b_base", "h1-9b-d4-sft448/before"), ("9b_sft128", "h1-9b-d4-sft448/evaluations/step-128"),
 ("9b_sft512", "h1-9b-d4-sft448/after"), ("9b_more_sft_c2x", "c2x-9b448c128-sftcont/after"),
 ("9b_grpo_pq_g6x", "g6x-9b448c128-pq/after"), ("9b_grpo_pqcount_g8x", "g8x-9b448c128-pqcount/after"),
 ("9b_best_grpo_q4obj008s43", "q4-obj008-s43-r250-9b448c128/after"),
 ("27b_base", "h2-27b-d4-sft448/before"), ("27b_sft128", "h2-27b-d4-sft448/evaluations/step-128"),
 ("27b_sft512", "h2-27b-d4-sft448/after"), ("27b_grpo_pq_g7", "g7-27b448c128-pq/after"),
 ("27b_grpo_pqcount_g9", "g9-27b448c128-pqcount-try3/after"), ("fable", "fable"), ("oracle", "oracle"),
 # extras: replicates, controls, re-evaluations of the same start
 ("x_9b_start_as_evaluated_by_g6x_before", "g6x-9b448c128-pq/before"),
 ("x_27b_start_as_evaluated_by_g7_before", "g7-27b448c128-pq/before"),
 ("x_27b_grpo_pq_seed43_g7r", "g7r-27b448c128-pq-seed43/after"),
 ("x_27b_grpo_pq_g7_continued_to_800_g7b", "g7b-27b448c128-pq-resume429/after"),
 ("x_27b_g7_step150", "g7-27b448c128-pq/evaluations/step-150"), ("x_27b_g7_step300", "g7-27b448c128-pq/evaluations/step-300"),
 ("x_9b_grpo_pqcount_seed43_g8r", "g8r-9b448c128-pqcount-seed43/after"),
 ("x_9b_c2x_step300", "c2x-9b448c128-sftcont/evaluations/step-300"), ("x_9b_c2x_step450", "c2x-9b448c128-sftcont/evaluations/step-450"),
 ("x_9b_g6x_step300", "g6x-9b448c128-pq/evaluations/step-300"),
 ("x_9b_sftctl_lr2e5_s42", "q4-sftctl-lr2e5-s42-9b448c128/after"), ("x_9b_sftctl_lr2e5_s43", "q4-sftctl-lr2e5-s43-9b448c128/after"),
 ("x_9b_sftdose_lr1e4_s42", "q4-sftdose-lr1e4-s42-9b448c128/after"),
 ("x_9b_obj008_s42", "q4-obj008-s42-9b448c128-evalafter/after"), ("x_9b_obj025_s42", "q3a-obj025-9b448c128/after"),
 ("x_9b_obj025_s43", "q4-obj025-s43-9b448c128/after"), ("x_9b_obj050_s42", "q3a-obj050-9b448c128/after"),
 ("x_9b_obj100_s42", "q4-obj100-s42-9b448c128/after"),
 ("x_27b_sft256", "h2-27b-d4-sft448/evaluations/step-256"), ("x_27b_sft384", "h2-27b-d4-sft448/evaluations/step-384"),
]
R = {}
g = {}
for key, src in GREEDY:
    try: rs = recs(src)
    except FileNotFoundError: g[key] = {"missing": src}; continue
    assert len(rs) == 64, (key, len(rs))
    R[key] = {r["id"]: r for r in rs} if "id" in rs[0] else {i: r for i, r in enumerate(rs)}
    tp, fp, fn = (sum(r[k] for r in rs) for k in ("tp", "fp", "fn"))
    iou = sum(r["sq"] * r["tp"] for r in rs if r["tp"])
    rq = tp / (tp + fp / 2 + fn / 2); sq = iou / tp
    inv = sum(1 for r in rs if r.get("format_valid") is False) if "format_valid" in rs[0] else None
    g[key] = dict(source=src, pq_mean=sum(r["pq"] for r in rs) / 64, tp=tp, fp=fp, fn=fn, gt=tp + fn, rq=rq, sq=sq,
                  pq_pooled=rq * sq, precision=tp / (tp + fp), recall=tp / (tp + fn), invalid=inv,
                  boxes_per_crop=(tp + fp) / 64)
out["greedy"] = g

# --- gap to the oracle: how much is detection (RQ) vs outline (SQ) ---
def gap(model, top="oracle"):
    m, o = g[model], g[top]
    d = o["pq_pooled"] - m["pq_pooled"]
    rq_first = (o["rq"] - m["rq"]) * m["sq"] / d        # lift RQ to oracle holding SQ at ours
    sq_second = (o["sq"] - m["sq"]) * o["rq"] / d
    sq_first = (o["sq"] - m["sq"]) * m["rq"] / d        # lift SQ first holding RQ at ours
    rq_second = (o["rq"] - m["rq"]) * o["sq"] / d
    lr = np.log(o["rq"] / m["rq"]); ls = np.log(o["sq"] / m["sq"])
    return dict(gap_pooled_pq=d, pq_if_rq_oracle_sq_ours=o["rq"] * m["sq"], pq_if_sq_oracle_rq_ours=m["rq"] * o["sq"],
                rq_share_rq_first=rq_first, sq_share_rq_first=sq_second, rq_share_sq_first=rq_second,
                sq_share_sq_first=sq_first, rq_share_shapley=(rq_first + rq_second) / 2, rq_share_log=lr / (lr + ls))
out["gap_to_oracle"] = {k: gap(k) for k in ("27b_grpo_pq_g7", "27b_sft128", "9b_grpo_pq_g6x", "9b_sft128", "fable")}

# --- paired crop bootstrap on greedy differences (2000 draws, seed 0) ---
rng = np.random.default_rng(0)
BOOT = rng.integers(0, 64, (2000, 64))
def paired(a, b):
    ids = sorted(R[a]); assert ids == sorted(R[b])
    D = np.array([[R[a][i][k] - R[b][i][k] for k in ("pq", "tp", "fp", "fn")] for i in ids], float)
    res = {}
    for j, k in enumerate(("pq", "tp", "fp", "fn")):
        col = D[:, j]; scale = 1 / 64 if k == "pq" else 1
        draws = col[BOOT].sum(1) * scale
        res[k] = [float(col.sum() * scale), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    return res
PAIRS = [("27b_grpo_pq_g7", "27b_sft128"), ("27b_grpo_pq_g7", "27b_sft512"), ("x_27b_grpo_pq_seed43_g7r", "27b_sft128"),
         ("x_27b_grpo_pq_seed43_g7r", "27b_sft512"), ("x_27b_grpo_pq_g7_continued_to_800_g7b", "27b_sft512"),
         ("27b_grpo_pq_g7", "x_27b_grpo_pq_seed43_g7r"), ("27b_grpo_pqcount_g9", "27b_sft128"),
         ("9b_grpo_pq_g6x", "9b_more_sft_c2x"), ("9b_grpo_pq_g6x", "x_9b_c2x_step450"), ("9b_grpo_pq_g6x", "9b_sft128"),
         ("9b_grpo_pqcount_g8x", "9b_more_sft_c2x"), ("9b_grpo_pqcount_g8x", "x_9b_c2x_step300"),
         ("x_9b_grpo_pqcount_seed43_g8r", "9b_sft128"), ("9b_grpo_pqcount_g8x", "x_9b_grpo_pqcount_seed43_g8r"),
         ("x_9b_obj008_s42", "x_9b_sftctl_lr2e5_s42"), ("9b_best_grpo_q4obj008s43", "x_9b_sftctl_lr2e5_s43"),
         ("x_9b_obj025_s42", "x_9b_sftctl_lr2e5_s42"), ("x_9b_obj025_s43", "x_9b_sftctl_lr2e5_s43"),
         ("x_9b_obj050_s42", "x_9b_sftctl_lr2e5_s42"), ("x_9b_obj100_s42", "x_9b_sftctl_lr2e5_s42"),
         ("x_9b_sftctl_lr2e5_s42", "x_9b_sftctl_lr2e5_s43"), ("9b_more_sft_c2x", "9b_sft128"), ("9b_sft512", "9b_sft128"),
         ("27b_sft512", "27b_sft128"), ("27b_sft128", "9b_sft128"), ("9b_sft128", "fable"), ("9b_sft128", "9b_base"),
         ("x_9b_start_as_evaluated_by_g6x_before", "9b_sft128"), ("x_27b_start_as_evaluated_by_g7_before", "27b_sft128")]
out["paired_greedy"] = {f"{a} - {b}": paired(a, b) for a, b in PAIRS if a in R and b in R}

# --- coverage (k = 16 at T = 1; box IoU > 0.5, no SAM) ---
COV = {"9b_sft128": "s9-h1c128", "9b_sft128_resample_seed43": "s9-h1c128-seed43", "9b_sft512": "s9-h1c512",
       "9b_more_sft_c2x": "c2x", "9b_grpo_pq_g6x": "g6x", "9b_grpo_pqcount_g8x": "g8x", "9b_grpo_obj025": "q3a-obj025",
       "9b_obj008_s43_r250": "q4-obj008-s43-r250-c300", "9b_sftctl_lr2e5_s42": "q4-sftctl-lr2e5-s42-c300",
       "9b_sftctl_lr2e5_s43": "q4-sftctl-lr2e5-s43-c300",
       "27b_sft128": "s27-h2c128", "27b_grpo_pq_g7": "g7", "27b_grpo_pq_g7r_seed43": "n2-g7r", "27b_grpo_pqcount_g9": "n2-g9",
       "fable": None}
T = {}
cov = {}
for key, arm in COV.items():
    p = FABLE / "scores/samples/tiles.jsonl" if arm is None else Q2A / arm / "tiles.jsonl"
    if not p.exists(): cov[key] = {"missing": str(p)}; continue
    ts = jl(p); assert len(ts) == 64
    T[key] = {t["id"]: t for t in ts}
    gt = sum(len(t["gids"]) for t in ts); sl = sum(len(t["slivers"]) for t in ts)
    hit = sum(sum(c > 0 for c in t["hit_counts"]) for t in ts)
    hit_ns = sum(sum(c > 0 and gid not in t["slivers"] for c, gid in zip(t["hit_counts"], t["gids"])) for t in ts)
    k = ts[0]["samples"]
    meta = {}
    if arm is not None:
        A = json.load(open(Q2A / arm / "arguments.json"))
        meta = dict(init_adapter=(A.get("init_adapter") or "").split("runs/")[-1], eval_adapter=(A.get("eval_adapter") or "").split("runs/")[-1],
                    seed=A.get("seed"), temperature=A.get("temperature"), samples=A.get("samples"), min_pixels=A.get("min_pixels"))
    cov[key] = dict(arm=arm or "fable scores/samples", gt=gt, slivers=sl, gt_no_sliver=gt - sl, union16=hit / gt, never_hit_n=gt - hit,
                    union16_no_sliver=hit_ns / (gt - sl), never_hit_no_sliver_n=gt - sl - hit_ns,
                    per_sample_recall=sum(sum(t["hit_counts"]) for t in ts) / (gt * k),
                    boxes_per_sample=sum(sum(t["objects"]) for t in ts) / (64 * k), invalid_samples=sum(t["invalid"] for t in ts),
                    sample_precision=sum(sum(t["hit_counts"]) for t in ts) / max(1, sum(sum(t["objects"]) for t in ts)), **meta)
out["coverage"] = cov

# --- never-found nuclei: 9B start vs more SFT (c2x), from tiles ---
def hits(key): return {(i, gid): (c, gid in t["slivers"]) for i, t in T[key].items() for c, gid in zip(t["hit_counts"], t["gids"])}
def never_flow(a, b):
    A, B = hits(a), hits(b)
    nevA = {n for n, (c, s) in A.items() if c == 0}; nevB = {n for n, (c, s) in B.items() if c == 0}
    sl = {n for n, (c, s) in A.items() if s}
    return dict(never_a=len(nevA), never_a_sliver=len(nevA & sl), never_a_whole=len(nevA - sl),
                never_b=len(nevB), never_b_sliver=len(nevB & sl), never_b_whole=len(nevB - sl),
                never_both=len(nevA & nevB), never_both_sliver=len(nevA & nevB & sl), never_both_whole=len((nevA & nevB) - sl),
                rescued_by_b=len(nevA - nevB), rescued_whole=len((nevA - nevB) - sl), newly_lost_in_b=len(nevB - nevA),
                newly_lost_whole=len((nevB - nevA) - sl), net_whole_found_change=len(nevA - sl) - len(nevB - sl))
out["never_found"] = {f"{a} -> {b}": never_flow(a, b) for a, b in [("9b_sft128", "9b_more_sft_c2x"), ("9b_sft128", "9b_grpo_pq_g6x"),
    ("9b_sft128", "9b_grpo_pqcount_g8x"), ("9b_sft128", "9b_sft128_resample_seed43"), ("27b_sft128", "27b_grpo_pq_g7"),
    ("27b_sft128", "27b_grpo_pqcount_g9"), ("9b_sft128", "27b_sft128")] if a in T and b in T}
rows = list(csv.DictReader(open(NOTES / "paper-1119/analysis/q5-sft-misses/nuclei.csv")))
st = [r for r in rows if r["group"] == "stuck"]; whole = [r for r in st if r["sliver"] == "False"]
out["stuck_q5_csv"] = dict(stuck=len(st), sliver=sum(r["sliver"] == "True" for r in st), whole=len(whole),
    whole_touching_flag=sum(r["touching"] == "True" for r in whole), whole_edge_truncated_flag=sum(r["edge"] == "True" for r in whole),
    whole_low_contrast_lt25=sum(float(r["contrast"]) < 25 for r in whole),
    whole_best_sft_iou_ge_0p3=sum(float(r["best_iou_sft"]) >= 0.3 for r in whole),
    rescued=sum(r["group"] == "rescued" for r in rows), found=sum(r["group"] == "found" for r in rows))

# --- marginal box: within a crop, when a sampled answer has one more box, how much more TP (box IoU>0.5)? ---
def marginal(key):
    x, y = [], []
    for t in T[key].values():
        o = np.array(t["objects"], float); m = np.array(t["matched_per_sample"], float)
        x += list(o - o.mean()); y += list(m - m.mean())
    x, y = np.array(x), np.array(y)
    slope = float((x * y).sum() / (x * x).sum())
    return dict(tp_per_extra_box=slope, fp_per_extra_box=1 - slope)
out["marginal_box_within_crop_k16"] = {k: marginal(k) for k in T}
# last-written boxes: precision by position in the answer for the 9B start (needs the parser + matcher)
try:
    import sys
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RLVR / "support-worktree-20261119/scripts")); sys.path.insert(0, str(RLVR / "support-worktree-20261119"))
    from nucleus_rl.rewards import parse_completion
    from support_eval import match
    from PIL import Image
    MAN = {r["id"]: r for r in jl(DATA / "validation.jsonl")}
    def by_position(arm):
        S = {s["id"]: s for s in jl(Q2A / arm / "samples.jsonl")}
        pos = {}; last = [0, 0]; lastfull = [0, 0]
        for cid, rec in MAN.items():
            lab = np.asarray(Image.open(DATA / rec["mask_path"])).astype(np.int64); size = lab.shape[0]
            gb = []
            for gid in [int(v) for v in np.unique(lab[lab > 0])]:
                yx = np.argwhere(lab == gid); gb.append([yx[:, 1].min(), yx[:, 0].min(), yx[:, 1].max() + 1, yx[:, 0].max() + 1])
            for text in S[cid]["texts"]:
                p = parse_completion(text, width=1000, height=1000, max_objects=8)
                if not p.valid or not p.objects: continue
                bs = [[v * size / 1000 for v in o.box] for o in p.objects]
                full = match(bs, gb)
                # is box i a hit? compare matches with and without it (greedy one-to-one): hit if removing it loses a match
                for i in range(len(bs)):
                    less = match(bs[:i] + bs[i + 1:], gb)
                    h = len(full) > len(less)
                    a = pos.setdefault(i + 1, [0, 0]); a[0] += h; a[1] += 1
                    if i == len(bs) - 1: last[0] += h; last[1] += 1
        return dict(precision_by_position={k: [v[0], v[1], v[0] / v[1]] for k, v in sorted(pos.items())},
                    last_box_precision=last[0] / last[1], last_box_n=last[1])
    out["box_precision_by_position"] = {"9b_sft128": by_position("s9-h1c128"), "27b_sft128": by_position("s27-h2c128")}
except Exception as e:  # noqa
    out["box_precision_by_position"] = {"error": repr(e)}
out["break_even_pstar_F1_over_2"] = {k: g[k]["rq"] / 2 for k in ("9b_sft128", "27b_sft128")}

# --- cost per step and settings from run summaries ---
cost = {}
for d in sorted(os.listdir(RUNS)):
    a, s = RUNS / d / "arguments.json", RUNS / d / "summary.json"
    if not (a.exists() and s.exists()): continue
    A, S = json.load(open(a)), json.load(open(s))
    cost[d] = dict(objective=A.get("objective", "sft(h-run)"), model=A["model"], seed=A.get("seed"), min_pixels=A.get("min_pixels"),
        reward=A.get("reward") if A.get("objective") == "grpo" else None, group_size=A.get("group_size") if A.get("objective") == "grpo" else None,
        prompts_per_step=A.get("prompts_per_step", A.get("gradient_accumulation")), temperature=A.get("temperature"), beta=A.get("beta"),
        lr=A.get("learning_rate"), warmup=A.get("warmup_steps"), lora_rank=A.get("lora_rank"), lora_alpha=A.get("lora_alpha"),
        max_steps=A.get("max_steps"), steps_done=S.get("optimizer_steps"), stop_reason=S.get("stop_reason"),
        s_per_step=S.get("mean_step_seconds") or S.get("mean_optimizer_step_seconds"), train_hours=(S.get("training_elapsed_seconds") or 0) / 3600,
        train_examples=S.get("train_examples"), validation_examples=S.get("validation_examples"),
        init=(A.get("init_adapter") or "").split("runs/")[-1], max_completion_length=A.get("max_completion_length"),
        eval_max_completion_length=A.get("eval_max_completion_length"), wall_time_minutes=A.get("wall_time_minutes"))
out["runs"] = cost
def sps(d): return cost[d]["s_per_step"]
out["cost_ratio"] = dict(g6x_over_c2x=sps("g6x-9b448c128-pq") / sps("c2x-9b448c128-sftcont"),
    g6x_s=sps("g6x-9b448c128-pq"), c2x_s=sps("c2x-9b448c128-sftcont"), h1_s_4_examples_per_step=sps("h1-9b-d4-sft448"),
    g7_s=sps("g7-27b448c128-pq"), h2_s_4_examples_per_step=sps("h2-27b-d4-sft448"),
    q3a_obj025_alone_s=sps("q3a-obj025-9b448c128"), sftctl_s=sps("q4-sftctl-lr2e5-s42-9b448c128"),
    g7_over_h2_per_example=sps("g7-27b448c128-pq") / (sps("h2-27b-d4-sft448") / 2))

# --- data split ---
def split(name):
    rs = jl(DATA / f"{name}.jsonl")
    return dict(crops=len(rs), nuclei=sum(r["instance_count"] for r in rs), patients=len({r["patient_id"] for r in rs}),
                source_images=len({r["source_image_id"] for r in rs}), patient_ids=sorted({r["patient_id"] for r in rs}),
                crop_px=sorted({r["bbox_xyxy"][2] - r["bbox_xyxy"][0] for r in rs}),
                truncated_nuclei=sum(len(r.get("truncated_instance_ids", [])) for r in rs),
                nuclei_per_crop_min_max=[min(r["instance_count"] for r in rs), max(r["instance_count"] for r in rs)])
out["data"] = {n: split(n) for n in ("train", "validation")}
out["data"]["overlap_patients"] = sorted(set(out["data"]["train"]["patient_ids"]) & set(out["data"]["validation"]["patient_ids"]))
fp_ = json.load(open(DATA / "frozen_protocol.json"))
out["data"]["excluded_annotation_images"] = [e["id"] for e in fp_.get("excluded_canonical_annotation_images", [])]
out["data"]["sampling"] = fp_.get("sampling")

# --- Fable single-call spread over the 16 sampled calls ---
fs = json.load(open(FABLE / "scores/samples_pq/summary.json"))["samples"]
pqs = [s["mean_pq"] for s in fs]
out["fable_16_single_call_pq"] = dict(n=len(pqs), min=min(pqs), max=max(pqs), mean=float(np.mean(pqs)), sd=float(np.std(pqs, ddof=1)))

(HERE / "computed.json").write_text(json.dumps(out, indent=1, default=float))
print("greedy"); [print(f" {k:42s} PQ {v['pq_mean']:.4f} TP/FP/FN {v['tp']}/{v['fp']}/{v['fn']} RQ {v['rq']:.4f} SQ {v['sq']:.4f} PQpool {v['pq_pooled']:.4f} inv {v['invalid']}") for k, v in g.items() if "tp" in v]
for sec in ("gap_to_oracle", "paired_greedy", "coverage", "never_found", "stuck_q5_csv", "marginal_box_within_crop_k16", "box_precision_by_position", "break_even_pstar_F1_over_2", "cost_ratio", "data", "fable_16_single_call_pq"):
    print("\n" + sec)
    v = out[sec]
    for k, x in (v.items() if isinstance(v, dict) else []):
        print(" ", k, json.dumps(x, default=float)[:900] if not isinstance(x, float) else round(x, 4))
