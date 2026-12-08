"""Turns computed.json (from build_ledger.py) plus cited passages into LEDGER.md and ledger.json."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
C = json.load(open(HERE / "computed.json"))
G, COV, NF, PG = C["greedy"], C["coverage"], C["never_found"], C["paired_greedy"]
RUN = "S-Seg-RLVR-/runs/grpo_20261020/"
Q2 = "local-notes/paper-1119/analysis/q2a-results/"
PLAN = "local-notes/paper-1119/RESEARCH-PLAN.md"
MR = "local-notes/mentor-report-1113/REPORT.md"
rows, corr = [], []
def add(key, label, value, source, status="verified", note=""):
    rows.append(dict(key=key, label=label, value=str(value), source=source, status=status, note=note))
f3 = lambda x: f"{x:.3f}"
def ci(d, k, nd=3):
    v = d[k]; return (f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]" if nd else f"{v[0]:+.0f} [{v[1]:+.0f}, {v[2]:+.0f}]")

# ---------- greedy ----------
FACT = {"9b_base": (0.089, 48, 222, 336), "9b_sft128": (0.456, 227, 127, 157), "9b_sft512": (0.448, 231, 131, 153),
        "9b_more_sft_c2x": (0.452, 236, 154, 148), "9b_grpo_pq_g6x": (0.474, 222, 88, 162), "9b_grpo_pqcount_g8x": (0.475, 238, 119, 146),
        "9b_best_grpo_q4obj008s43": (0.493, 244, 111, 140), "27b_base": (0.188, 89, 183, 295), "27b_sft128": (0.493, 245, 105, 139),
        "27b_sft512": (0.497, 256, 113, 128), "27b_grpo_pq_g7": (0.538, 255, 67, 129), "27b_grpo_pqcount_g9": (0.498, 264, 114, 120),
        "fable": (0.271, 130, 226, 254), "oracle": (0.773, 372, 10, 12)}
FPOOL = {"9b_base": (.147, .665, .098), "9b_sft128": (.615, .752, .463), "9b_more_sft_c2x": (.610, .753, .459), "9b_grpo_pq_g6x": (.640, .760, .486),
         "27b_base": (.271, .660, .179), "27b_sft128": (.668, .747, .498), "27b_sft512": (.680, .747, .508), "27b_grpo_pq_g7": (.722, .756, .546),
         "fable": (.351, .758, .266), "oracle": (.971, .794, .771)}
LAB = {"9b_base": "9B base (no training)", "9b_sft128": "9B SFT@128 (RL start)", "9b_sft512": "9B SFT@512", "9b_more_sft_c2x": "9B more SFT (C2x control, 800 steps)",
       "9b_grpo_pq_g6x": "9B SFT+GRPO, PQ reward (G6x, 433 steps)", "9b_grpo_pqcount_g8x": "9B GRPO PQ+count (G8x, 357 steps)",
       "9b_best_grpo_q4obj008s43": "best 9B GRPO arm (per-object reward lambda 0.08, seed 43, 300 steps)", "27b_base": "27B base", "27b_sft128": "27B SFT@128 (RL start)",
       "27b_sft512": "27B SFT@512", "27b_grpo_pq_g7": "27B SFT+GRPO, PQ reward (G7, seed 42, 429 steps)", "27b_grpo_pqcount_g9": "27B GRPO PQ+count (G9, 438 steps)",
       "fable": "Claude Fable 5.2 zero-shot", "oracle": "Oracle (GT box+point into SAM2.1-tiny)"}
NOTE = {"9b_sft128": "Evaluated inside the H1 SFT run (max 1024 new tokens). The GRPO runs' own 'before' eval of the same checkpoint (merged adapter, max 512 tokens) reads 0.450 | 224/132/160.",
        "9b_more_sft_c2x": "Not steps-matched at its final adapter: C2x ran 800 SFT steps, G6x 433 and G8x 357 GRPO steps (wall-time stops). C2x at step 450 = 0.454 | 224/127/160; at step 300 = 0.426 | 208/134/176.",
        "9b_best_grpo_q4obj008s43": "Selected as max greedy PQ over 9B arms on these same 64 crops. Same-reward seed 42 = 0.478 | 230/101/154. Its seed-matched SFT control = 0.447 | 215/129/169.",
        "27b_grpo_pq_g7": "Single best of the family. Seed-43 replicate (G7r, 404 steps) = 0.525 | 250/87/134; the same run continued to 800 steps (G7b) = 0.524 | 253/86/131. No 27B continued-SFT control exists on these crops.",
        "27b_grpo_pqcount_g9": "1 invalid answer of 64. FP did not drop vs the start (114 vs 105).",
        "fable": "One default-sampled call per crop (no temperature control, thinking at effort low). 16 single-call repeats: PQ 0.231-0.294, mean 0.265, sd 0.019.",
        "27b_sft128": "G7's own 'before' eval of this checkpoint: 0.4935 | 244/104/140.",
        "9b_base": "20 of 64 answers invalid (verified: format_valid false).", "oracle": "oracle.json macro_pq 0.7731, tp 372 of 384."}
for k, fact in FACT.items():
    g = G[k]; src = ("local-notes/fable-baseline-20261201/scores/greedy/per_crop.jsonl" if k == "fable" else RUN + ("diag-oracle/oracle.json" if k == "oracle" else g["source"] + "/completions.jsonl"))
    ok = round(g["pq_mean"], 3) == fact[0] and (g["tp"], g["fp"], g["fn"]) == fact[1:]
    add(f"greedy.{k}", LAB[k] + ": per-crop mean PQ | TP/FP/FN", f"{g['pq_mean']:.3f} | {g['tp']}/{g['fp']}/{g['fn']}", src, "verified" if ok else "differs", NOTE.get(k, ""))
    if not ok: corr.append(f"greedy {k}: fact pack {fact}, files give {g['pq_mean']:.3f} | {g['tp']}/{g['fp']}/{g['fn']}")
add("greedy.9b_base.invalid", "9B base invalid answers", f"{G['9b_base']['invalid']} of 64", RUN + "h1-9b-d4-sft448/before/completions.jsonl (format_valid)")
for k, fact in FPOOL.items():
    g = G[k]; got = (round(g["rq"], 3), round(g["sq"], 3), round(g["pq_pooled"], 3)); ok = all(abs(x - y) < 0.00061 for x, y in zip((g["rq"], g["sq"], g["pq_pooled"]), fact))
    add(f"pooled.{k}", LAB[k] + ": pooled RQ / SQ / PQ", f"{g['rq']:.3f} / {g['sq']:.3f} / {g['pq_pooled']:.3f}", "recomputed from the same per-crop records (sq*tp summed); matches paper-1119/analysis/q6-rq-sq/rq_sq.csv", "verified" if ok else "differs")
    if not ok: corr.append(f"pooled {k}: fact pack {fact}, files give {got}")
for k in ("9b_sft512", "9b_grpo_pqcount_g8x", "9b_best_grpo_q4obj008s43", "27b_grpo_pqcount_g9"):
    g = G[k]; add(f"pooled.{k}", LAB[k] + ": pooled RQ / SQ / PQ (not in fact pack)", f"{g['rq']:.3f} / {g['sq']:.3f} / {g['pq_pooled']:.3f}", "recomputed; matches rq_sq.csv")
sqs = [G[k]["sq"] for k in FACT if k not in ("9b_base", "27b_base", "oracle")]
add("sq.range_trained", "SQ range over all trained Qwen rows + Fable", f"{min(sqs):.3f}-{max(sqs):.3f} (base models 0.665 / 0.660; oracle 0.794)", "computed.json greedy", "verified", "'SQ ~0.75 everywhere once boxes are decent' holds.")

# extras
for k, lab in [("x_27b_grpo_pq_seed43_g7r", "27B GRPO PQ, seed 43 replicate (G7r)"), ("x_27b_grpo_pq_g7_continued_to_800_g7b", "27B GRPO PQ, G7 continued 429->800 steps (G7b)"),
               ("x_9b_grpo_pqcount_seed43_g8r", "9B GRPO PQ+count, seed 43 (G8r, 190 steps)"), ("x_9b_c2x_step450", "9B more SFT at step 450 (closest to G6x's 433 steps)"),
               ("x_9b_sftctl_lr2e5_s42", "9B SFT control lr 2e-5, 300 steps, seed 42"), ("x_9b_sftctl_lr2e5_s43", "9B SFT control lr 2e-5, 300 steps, seed 43"),
               ("x_9b_obj008_s42", "9B GRPO per-object lambda 0.08, seed 42"), ("x_9b_obj025_s42", "9B GRPO per-object lambda 0.25, seed 42"),
               ("x_9b_obj025_s43", "9B GRPO per-object lambda 0.25, seed 43"), ("x_9b_start_as_evaluated_by_g6x_before", "9B RL start as re-evaluated by G6x 'before'")]:
    g = G[k]; add(f"greedy.{k}", lab + ": PQ | TP/FP/FN", f"{g['pq_mean']:.3f} | {g['tp']}/{g['fp']}/{g['fn']}", RUN + g["source"] + "/completions.jsonl", "verified", "extra row, not in fact pack")

# ---------- gap ----------
gp = C["gap_to_oracle"]["27b_grpo_pq_g7"]
add("gap.27b_g7.detection_share", "Share of the pooled-PQ gap to the oracle (0.546 -> 0.771 = 0.226) due to detection (RQ), best 27B model",
    f"{gp['rq_share_rq_first']*100:.0f}% if RQ is lifted first (SQ held at ours: PQ would be {gp['pq_if_rq_oracle_sq_ours']:.3f}); {gp['rq_share_sq_first']*100:.0f}% if SQ is lifted first (SQ alone gives only {gp['pq_if_sq_oracle_rq_ours']:.3f}); average of the two orders {gp['rq_share_shapley']*100:.0f}%",
    "build_ledger.py gap(); inputs = pooled RQ/SQ above", "verified", "'~85%' is the order-averaged value; say 'about 85% (83-88% depending on order)'.")
for k in ("27b_sft128", "9b_grpo_pq_g6x", "9b_sft128", "fable"):
    x = C["gap_to_oracle"][k]
    add(f"gap.{k}.detection_share", f"Detection share of gap to oracle, {k}", f"{x['rq_share_rq_first']*100:.0f}% / {x['rq_share_sq_first']*100:.0f}% (RQ first / SQ first), avg {x['rq_share_shapley']*100:.0f}%; gap {x['gap_pooled_pq']:.3f}", "build_ledger.py gap()")
add("gap.headline", "Headline gap, per-crop mean PQ", f"best 27B {G['27b_grpo_pq_g7']['pq_mean']:.3f} vs oracle {G['oracle']['pq_mean']:.3f} = {G['oracle']['pq_mean']-G['27b_grpo_pq_g7']['pq_mean']:.3f}; our best reaches {G['27b_grpo_pq_g7']['pq_mean']/G['oracle']['pq_mean']*100:.0f}% of the ceiling", "computed.json", "verified", "With the two-seed mean (0.531) it is 69%.")

# ---------- coverage ----------
FC = {"9b_sft128": (.789, .874), "9b_more_sft_c2x": (.812, .880), "9b_grpo_pq_g6x": (.719, .807), "9b_grpo_pqcount_g8x": (.786, .868),
      "27b_sft128": (.831, .893), "27b_grpo_pq_g7": (.776, .840), "27b_grpo_pqcount_g9": (.828, .902), "fable": (.615, .687)}
for k, c in COV.items():
    if "union16" not in c: continue
    src = ("local-notes/fable-baseline-20261201/scores/samples/tiles.jsonl" if k == "fable" else Q2 + c["arm"] + "/tiles.jsonl")
    st = "verified"
    if k in FC and (round(c["union16"], 3), round(c["union16_no_sliver"], 3)) != FC[k]:
        st = "differs"; corr.append(f"coverage {k}: fact pack {FC[k]}, files give {c['union16']:.3f} / {c['union16_no_sliver']:.3f}")
    add(f"coverage.{k}", f"Coverage k=16, {k}: union@16 | no slivers | per-sample recall | boxes/sample | never hit | invalid samples",
        f"{c['union16']:.3f} | {c['union16_no_sliver']:.3f} | {c['per_sample_recall']:.3f} | {c['boxes_per_sample']:.2f} | {c['never_hit_n']}/384 | {c['invalid_samples']}/1024",
        src, st, ("in fact pack" if k in FC else "extra row") + (f"; eval adapter {c.get('eval_adapter')}" if c.get("eval_adapter") else ""))
add("coverage.slivers", "Slivers (cut by crop edge and < 100 px in the 128 px crop) among the 384 nuclei", f"{COV['9b_sft128']['slivers']} (leaves {COV['9b_sft128']['gt_no_sliver']})", Q2 + "s9-h1c128/tiles.jsonl", "verified")
add("coverage.noise", "Coverage noise: same 9B start resampled with seed 43", f"union {COV['9b_sft128_resample_seed43']['union16']:.3f} vs {COV['9b_sft128']['union16']:.3f}; no-sliver {COV['9b_sft128_resample_seed43']['union16_no_sliver']:.3f} vs {COV['9b_sft128']['union16_no_sliver']:.3f}",
    Q2 + "s9-h1c128-seed43/tiles.jsonl; " + PLAN + " log 2026-11-27T00:50 (noise bar 0.039)", "verified", "Union gaps below ~0.04 are noise: 'more SFT 0.812 vs start 0.789' is NOT beyond noise; the GRPO-PQ drops (-0.070 at 9B, -0.055 at 27B) are. G7r seed 43: 0.784.")

# ---------- never found ----------
n = NF["9b_sft128 -> 9b_more_sft_c2x"]; r = NF["9b_sft128 -> 9b_sft128_resample_seed43"]; s = C["stuck_q5_csv"]
add("never.start", "Nuclei never hit in 16 tries by the 9B SFT start", f"{n['never_a']} of 384 ({n['never_a_sliver']} slivers, {n['never_a_whole']} whole)", Q2 + "s9-h1c128/tiles.jsonl")
add("never.both", "Of those 81, still never hit after more SFT (C2x)", f"{n['never_both']} ({n['never_both_sliver']} slivers, {n['never_both_whole']} whole); {n['rescued_by_b']} rescued ({n['rescued_whole']} whole)", Q2 + "c2x/tiles.jsonl; q5-sft-misses/summary.json", "verified",
    f"Wording caution: C2x itself never hits {n['never_b']} nuclei ({n['never_b_sliver']} slivers, {n['never_b_whole']} whole) because it newly loses {n['newly_lost_in_b']} that the start found. '48 remain' means 48 of the original 81. Resampling the SAME start with another seed also 'rescues' {r['rescued_by_b']} of the 81 (and loses {r['newly_lost_in_b']}), so much of the 33 is sampling luck.")
add("never.net_whole", "Net change in whole (non-sliver) nuclei ever found, start -> more SFT", f"+{n['net_whole_found_change']} (285 -> 287 of 326)", "build_ledger.py never_flow()", "verified")
add("never.split_7_5_5", "Split of the 17 whole stuck nuclei: 7 touching / 5 faint / 5 elongated-or-edge", "not reproducible from files",
    "paper-1119/analysis/q5-sft-misses/{nuclei.csv,sheet_stuck_*.png}", "unverified",
    f"No note records this split; it looks like a by-eye reading of the sheets. nuclei.csv flags for the 17 (overlapping): touching a neighbour {s['whole_touching_flag']}, cut by crop edge {s['whole_edge_truncated_flag']}, low contrast (<25) {s['whole_low_contrast_lt25']}, near miss (best box IoU 0.3-0.5) {s['whole_best_sft_iou_ge_0p3']}. Use these flags or say 'by eye'.")
for k in ("9b_sft128 -> 9b_grpo_pq_g6x", "27b_sft128 -> 27b_grpo_pq_g7", "9b_sft128 -> 9b_grpo_pqcount_g8x", "27b_sft128 -> 27b_grpo_pqcount_g9"):
    x = NF[k]; add(f"never.flow.{k.replace(' -> ', '__')}", f"Never-hit nuclei, {k}", f"{x['never_a']} -> {x['never_b']} (rescued {x['rescued_by_b']}, newly lost {x['newly_lost_in_b']})", "tiles.jsonl of both arms", "verified", "extra row")

# ---------- marginal box ----------
m = C["marginal_box_within_crop_k16"]; bp = C["box_precision_by_position"]
add("marginal.box", "An extra box from the SFT model: share that is a hit / a false alarm",
    f"9B start {m['9b_sft128']['tp_per_extra_box']:.2f} / {m['9b_sft128']['fp_per_extra_box']:.2f}; 27B start {m['27b_sft128']['tp_per_extra_box']:.2f} / {m['27b_sft128']['fp_per_extra_box']:.2f} (within-crop slope of hits on boxes over the 16 samples, box IoU>0.5)",
    "build_ledger.py marginal() on " + Q2 + "{s9-h1c128,s27-h2c128}/tiles.jsonl", "verified",
    "'About 30% / 70%' is fair as a round figure (0.27-0.35 across SFT arms; resample 0.33). The original 0.30/0.70 in " + MR + " sec 3(b) was measured on 27B trustmix training rollouts; the same passage gives 0.18/0.82 for the October MoNuSeg rollouts. outside-the-box-1126/PLAN.md says 25-34%.")
add("marginal.breakeven", "Break-even P(hit) for one more box under PQ (= F1/2, here pooled RQ/2)", f"9B start {C['break_even_pstar_F1_over_2']['9b_sft128']:.2f}; 27B start {C['break_even_pstar_F1_over_2']['27b_sft128']:.2f}", PLAN + " log 2026-11-26 'Break-even law'; outside-the-box-1126/PLAN.md Z3", "verified", "So the marginal box (0.33-0.35) sits right at break-even, not clearly below it: say 'an extra box is a coin-flip bet at best', not 'clearly loses'.")
if "9b_sft128" in bp:
    add("marginal.last_box", "Precision of the last box written in a sampled answer (box IoU>0.5)", f"9B start {bp['9b_sft128']['last_box_precision']:.2f}; 27B start {bp['27b_sft128']['last_box_precision']:.2f}; 8th box 9B {bp['9b_sft128']['precision_by_position']['8'][2]:.2f}", "build_ledger.py by_position() with support-worktree parser+matcher on samples.jsonl", "verified", "extra row; average sample precision 9B start 0.47, 27B start 0.57.")

# ---------- cost, noise, pairs ----------
cr = C["cost_ratio"]
add("cost.per_step", "Wall seconds per optimizer step, 9B at 448 px (H200)", f"GRPO G6x {cr['g6x_s']:.1f} s vs continued SFT C2x {cr['c2x_s']:.1f} s = {cr['g6x_over_c2x']:.0f}x; GRPO run alone on a GPU {cr['q3a_obj025_alone_s']:.0f} s (9x)",
    RUN + "{g6x-9b448c128-pq,c2x-9b448c128-sftcont,q3a-obj025-9b448c128}/summary.json mean_step_seconds; outside-the-box-1126/PLAN.md cost table (31-33 s alone, 52-53 s paired, SFT 3.7 s)", "differs",
    "Fact pack says ~45 s vs ~4.4 s. 45 s is right (43.8). 4.4 s is the Oct-17 SFT suite figure in CLAUDE.md, not this setup; the matched SFT control is 3.7 s. Both steps process 2 crops (GRPO: 2 crops x 8 sampled answers + SAM scoring). 'About 10x' (9-12x) stands. 27B: GRPO 69 s/step.")
corr.append("SFT cost per step: fact pack '~4.4 s' is the Oct-17 SFT-suite figure (CLAUDE.md); the matched continued-SFT control here runs 3.7 s/step (c2x summary.json), GRPO 43.8 s/step (31-33 s when alone on the GPU) -> 9-12x, so 'about 10x' is fine.")
add("noise.eval", "Evaluation noise of one greedy eval on 64 crops", "about +-0.03 PQ (rule of thumb used in the log: a gap under 0.03 PQ or 20 TP is noise)", "CLAUDE.md 'Evaluation noise is about +-0.03'; " + PLAN + " log lines 145, 175, 216 (PREREG Night 1)", "verified",
    f"Recomputed support: paired crop-bootstrap 95% CI half-widths are 0.02-0.035; seed pairs differ by {abs(PG['27b_grpo_pq_g7 - x_27b_grpo_pq_seed43_g7r']['pq'][0]):.3f} (G7 vs G7r), {abs(PG['x_9b_sftctl_lr2e5_s42 - x_9b_sftctl_lr2e5_s43']['pq'][0]):.3f} (SFT controls), {abs(PG['9b_grpo_pqcount_g8x - x_9b_grpo_pqcount_seed43_g8r']['pq'][0]):.3f} (G8x vs G8r). Only 4 validation patients, so patient-level noise is larger than crop bootstraps show.")
for a, b, lab in [("27b_grpo_pq_g7", "27b_sft128", "27B GRPO PQ (G7) - its SFT start"), ("x_27b_grpo_pq_seed43_g7r", "27b_sft128", "27B GRPO PQ seed 43 (G7r) - SFT start"),
                  ("27b_grpo_pq_g7", "27b_sft512", "27B GRPO PQ (G7) - SFT 512 steps"), ("9b_grpo_pq_g6x", "9b_sft128", "9B GRPO PQ (G6x) - its SFT start"),
                  ("9b_grpo_pq_g6x", "9b_more_sft_c2x", "9B GRPO PQ (G6x) - more SFT (C2x final)"), ("9b_grpo_pq_g6x", "x_9b_c2x_step450", "9B GRPO PQ (G6x) - more SFT at step 450"),
                  ("9b_grpo_pqcount_g8x", "9b_more_sft_c2x", "9B GRPO PQ+count (G8x) - more SFT (C2x final)"),
                  ("9b_best_grpo_q4obj008s43", "x_9b_sftctl_lr2e5_s43", "best 9B arm (obj 0.08 s43) - seed-matched SFT control"), ("x_9b_obj008_s42", "x_9b_sftctl_lr2e5_s42", "obj 0.08 s42 - seed-matched SFT control"),
                  ("x_9b_obj025_s42", "x_9b_sftctl_lr2e5_s42", "obj 0.25 s42 - SFT control s42"), ("x_9b_obj025_s43", "x_9b_sftctl_lr2e5_s43", "obj 0.25 s43 - SFT control s43"),
                  ("9b_more_sft_c2x", "9b_sft128", "9B more SFT (C2x) - SFT start"), ("27b_sft128", "9b_sft128", "27B SFT start - 9B SFT start"), ("9b_sft128", "fable", "9B SFT start - Fable zero-shot"),
                  ("27b_grpo_pqcount_g9", "27b_sft128", "27B GRPO PQ+count (G9) - SFT start")]:
    d = PG[f"{a} - {b}"]
    add(f"paired.{a}__minus__{b}", "Paired diff, " + lab + ": dPQ | dTP | dFP (95% crop bootstrap)", f"{ci(d,'pq')} | {ci(d,'tp',0)} | {ci(d,'fp',0)}", "build_ledger.py paired(), 2000 crop bootstraps seed 0", "verified", "recomputed here; not from a prior note")
add("rl.gain_range", "Greedy PQ gain of RL over its SFT start", "9B: +0.018 (G6x), +0.019 (G8x), +0.037 (best arm, selected); 27B: +0.045 (G7 s42), +0.032 (G7r s43), +0.004 (G9)", "paired rows above", "verified", "'+0.02 to +0.04' is right for PQ-type rewards; G7 seed 42 is +0.045 and its CI excludes 0 in both 27B seeds; all 9B PQ-reward CIs include 0. Reference start = h1/h2 step-128 eval.")
neg = [("G6x-C2x", PG["9b_grpo_pq_g6x - 9b_more_sft_c2x"]), ("G8x-C2x", PG["9b_grpo_pqcount_g8x - 9b_more_sft_c2x"]), ("obj008 s42-ctl", PG["x_9b_obj008_s42 - x_9b_sftctl_lr2e5_s42"]),
       ("obj008 s43-ctl", PG["9b_best_grpo_q4obj008s43 - x_9b_sftctl_lr2e5_s43"]), ("obj025 s42-ctl", PG["x_9b_obj025_s42 - x_9b_sftctl_lr2e5_s42"]), ("obj025 s43-ctl", PG["x_9b_obj025_s43 - x_9b_sftctl_lr2e5_s43"]),
       ("obj050 s42-ctl", PG["x_9b_obj050_s42 - x_9b_sftctl_lr2e5_s42"]), ("obj100 s42-ctl", PG["x_9b_obj100_s42 - x_9b_sftctl_lr2e5_s42"])]
nneg = sum(d["fp"][0] < 0 for _, d in neg); nsig = sum(d["fp"][2] < 0 for _, d in neg)
add("pairs.fp_drop_local", "9B GRPO arm vs an SFT control on the 64 crops: pairs where FP dropped", f"{nneg} of {len(neg)} (CI excludes 0 in {nsig}); dFP = " + ", ".join(f"{n_} {d['fp'][0]:+.0f}" for n_, d in neg), "paired rows; " + RUN + "*/after/completions.jsonl", "verified",
    "TP in the same pairs: " + ", ".join(f"{d['tp'][0]:+.0f}" for _, d in neg) + ". 27B has no SFT control here; vs its start FP is -38 (G7), -18 (G7r), +9 (G9, count reward).")
add("pairs.fp_drop_170suite", "27B GRPO vs matched continued SFT on the 170-tile mixed suite: pairs where FP dropped", "6 of 6 (CI excludes 0 in 2: G2 -40, G5 s42 -36); dPQ +0.003 to +0.013; dTP -20 to +11", MR + " sec 2 table", "verified", "Different validation set (170 tiles, 977 nuclei, trustmix), read from the report table, not recomputed. An older MoNuSeg-only pair: FP -106 [-136, -78].")

# ---------- settings ----------
RN = C["runs"]
add("prompt.system", "System prompt", "You locate individual cell nuclei in microscopy images. Return only the requested answer.", "support-worktree-20261119/nucleus_rl/sft_data.py sft_prompt_messages(); fable-baseline-20261201/inputs/inputs_meta.json", "verified", "Runs did not save the prompt text; the function is unchanged since 2026-10-17 per the Fable README (git log -L).")
add("prompt.user", "User prompt (after the image)", 'Locate every visible nucleus, at most 8 objects. For each nucleus give a tight box [x0,y0,x1,y1] and an interior foreground point [x,y]. Use normalized coordinates from 0 to 1000 independently for image width and height: 0<=x0<x1<=1000, 0<=y0<y1<=1000; the point must be inside its box and inside the image. Respond exactly as <answer>{"objects":[{"box":[x0,y0,x1,y1],"point":[x,y]}]}</answer>. Use one object per nucleus, with no prose or markdown.', "same as above", "verified")
add("pipeline.image", "Image fed to the VLM", "a 128x128 px crop of the slide image, upscaled (bicubic) to 448x448; patch 16, 2x2 merge -> 28x28 patches -> 196 visual tokens", "data preparation_report.json (crop_size 128); arguments.json min_pixels=max_pixels=200704; h1 adapter/processor_config.json; fable inputs.jsonl processor_grid_thw [1,28,28]", "differs",
    "Fact pack says '448x448 image crop'. The crop is 128x128 source pixels shown at 448x448. Nucleus areas and the '<100 px' sliver rule are in 128 px units.")
corr.append("Pipeline: the model input is a 128x128 px crop upscaled to 448x448 (196 visual tokens), not a native 448x448 crop; sliver '<100 px' is measured in the 128 px crop.")
add("pipeline.models", "Models", "Qwen/Qwen3.5-9B and Qwen/Qwen3.6-27B, thinking off; frozen SAM2.1 Hiera-tiny (sam2.1_hiera_tiny.pt); vision encoder hash unchanged before/after training", RUN + "*/arguments.json, metadata.json, summary.json (vision_sha256_unchanged, sam_freeze_verification)", "verified")
add("lora", "LoRA", "rank 16, alpha 32 (dropout 0.05 in SFT), language-model layers only: 9B 248 target modules / 43.3 M trainable params; 27B 496 / 116.7 M", RUN + "{h1-9b-d4-sft448,g7-27b448c128-pq}/{arguments,metadata}.json", "verified")
add("sft.settings", "SFT settings (H1 9B, H2 27B)", "lr 1e-4, linear warmup 16 then constant, AdamW, 512 steps x 4 crops per step (2048 exposures = 8 passes over 256 training crops), D4 flips/rotations, seed 42; checkpoint at step 128 (512 exposures = 2 passes) is the RL start. 5.7 s/step 9B, 11.4 s/step 27B", RUN + "h1-9b-d4-sft448/{arguments,summary,metadata}.json", "verified")
add("grpo.settings", "GRPO settings (G6x, G7 and all arms)", "group size 8 answers per crop, 2 crops per step, temperature 1.0, KL beta 0.04, lr 2e-5 (warmup 10), reward = format (0/1) + PQ, max 512 new tokens, D4 augmentation, seed 42; requested 800 steps but wall time stopped G6x at 433, G8x at 357, G7 at 429, G9 at 438; the q3a/q4 per-object arms ran 300 steps", RUN + "*/arguments.json + summary.json (optimizer_steps, stop_reason)", "verified", "Fact pack does not state steps; RL runs did not all reach the same step count.")
add("control.c2x", "'More SFT' control C2x", "same start (H1@128), lr 1e-4, 2 crops/step, 800 steps (1600 exposures); GRPO arms it is compared with ran 433 / 357 steps", RUN + "c2x-9b448c128-sftcont/{arguments,summary}.json", "differs", "Fact pack: 'control, steps-matched to RL'. Not matched at the final adapter (800 vs 433/357), and lr differs (1e-4 vs 2e-5). The cleanly matched controls are q4-sftctl-lr2e5 seeds 42/43 (300 steps, lr 2e-5) against the 300-step per-object arms. Neither is compute-matched.")
corr.append("'9B more SFT (control, steps-matched to RL)': C2x ran 800 SFT steps at lr 1e-4; G6x ran 433 and G8x 357 GRPO steps at lr 2e-5. Step-matched reference: C2x@450 = 0.454 | 224/127/160. Truly matched controls (seed, lr 2e-5, 300 steps) exist only for the per-object arms: 0.460 | 230/141/154 (s42), 0.447 | 215/129/169 (s43).")
d = C["data"]
add("data.split", "Train / validation split", f"train {d['train']['crops']} crops, {d['train']['nuclei']} nuclei, from {d['train']['source_images']} images/patients; validation {d['validation']['crops']} crops, {d['validation']['nuclei']} nuclei, from {d['validation']['source_images']} images/patients (TCGA-21-5786, AR-A1AS, B0-5710, G9-6363); no patient overlap; crops 128 px on a 128 px grid with 1-8 visible nuclei", "S-Seg-RLVR-/data/monuseg_official30_grpo_v1/{train,validation}.jsonl, frozen_protocol.json", "differs",
    "Fact pack: '30 official training images split by us'. Of the 30, 5 were excluded for annotation problems (degenerate polygons / NegativeROA), leaving 25 (21 train / 4 validation patients in the protocol); the 256 training crops actually come from 19 of the 21. Dense crops (>8 nuclei) are excluded by design. " + f"{d['validation']['truncated_nuclei']} of 384 validation nuclei touch the crop edge.")
corr.append("Data: 25 of the 30 official training images are usable (5 excluded for annotation problems); protocol split 21 train / 4 validation patients; the 256 training crops (1,584 nuclei) come from 19 images, the 64 validation crops (384 nuclei) from 4. Only crops with 1-8 nuclei are used.")
add("test_set", "Official MoNuSeg test set", "no test evaluation result exists locally; planned once after the Dec 2 freeze; archive recorded as unopened", PLAN + " log 2026-11-27T00:15 and 02:00, 04:45 (test prep); file names only under outside-the-box-1126/deliverables/testprep/", "verified", "Checked file names and log text only. The log's last entry is 2026-11-28; no entry reports a freeze or a test run. Do not present any test number.")
add("seeds", "Seeds / replicates per headline comparison", "SFT H1/H2: 1 seed each (42). 9B GRPO PQ (G6x): 1 seed. 9B PQ+count: 2 (G8x s42 357 steps, G8r s43 190 steps). 9B per-object 0.08 and 0.25: 2 seeds each with seed-matched SFT controls. 27B GRPO PQ: 2 seeds (G7 0.538, G7r 0.525) + G7 continued to 800 steps (0.524). 27B PQ+count: 1. C2x: 1. Fable: 1 greedy-equivalent call + 16 sampled calls. Coverage: 1 sampling seed per arm, plus a seed-43 resample of the 9B start.", RUN + "*/arguments.json; " + Q2, "verified", "Every validation number rests on 4 patients.")
# ---------- cited-only ----------
add("tried.gt_guided", "GT-guided GRPO (true answer added to each group) did not help", "PQ 0.562-0.575 vs control 0.568; TP -27 to +5 vs matched control; never-found share 19.3% -> 21.1%; fails the pre-registered rule", MR + " Summary item 3, sec 1 table, sec 2 table", "verified", "27B, 170-tile mixed suite; read from the report, not recomputed. 'Added as a 9th group member' is not stated in the report (it says 'inserted into each group'): unverified detail.")
add("tried.per_object", "Per-object reward (sum matched IoU - lambda*FP) did not add nuclei", "lambda 0.25 / 0.5 at 300 steps: TP 219 / 209 vs start 227, FP 74 / 82; union@16 0.714 / 0.711 (same narrowing as PQ reward)", PLAN + " log 2026-11-26 Q3a readout; paper-1119/analysis/q3a-support.txt; recomputed greedy rows", "verified", "lambda 0.08 kept coverage (0.789, seed 43) and is the selected best 9B arm.")
add("tried.forgiveness", "Near-miss forgiveness (IoU 0.3-0.5 neither paid nor fined) did not restore coverage", "union@16 0.737 / 0.742 (two seeds) vs start 0.789; verdict 'no cliff effect'", PLAN + " '2026-11-28 evening - Gate B: D1' table and verdict", "verified", "Greedy PQ 0.480 / 0.496, i.e. as good as other arms; it failed on coverage, not on PQ.")
add("tried.g16", "Group size 16 not robust", "PQ 0.560-0.571 over 3 seeds; TP +37, -23, +3 vs start", MR + " sec 1 table", "verified", "27B, 170-tile suite; not recomputed.")
add("tried.vision_lora", "Training the vision encoder with LoRA (SFT): pre-registered tie", "TP +70/+184/+120 of 3,526 in 3 seed pairs, below A's seed range 169 -> tie; PQ 0.569-0.574 vs 0.538-0.542 (+0.02 to +0.04 in every pair)", MR + " Summary item 4", "verified", "256 px tiles, different validation set; not recomputed.")
add("lit.yue", "'RL sharpens, it does not expand' reference", "Yue et al. 2025, arXiv:2504.13837 (NeurIPS 2025)", MR + " sec 3(a); local-notes/paper-1119/rlvr-claims-check-20261130.json", "verified", "The claims check notes Wen et al. (arXiv:2506.14245) published a rebuttal; present it as 'same pattern as', not as settled.")
add("course", "Course deliverable", "research report (30% of grade) + implementation plan; no deployed system required; proposal declared a proof of concept ('methods paper instead of a product')", "local-notes/final-deliverables-1126/REQUIREMENTS.md lines 6-9, 20, 66", "verified")
add("team", "Team", "Junyi Zhou and Iris Zhang, HDSC 325", "local-notes/final-deliverables-1126/REQUIREMENTS.md line 77; CLAUDE.md", "verified", "'Conny' as a nickname is not in these files.")
add("demo", "Demo overlays", "exist for 3 validation crops (greedy / grpo / vote)", "local-notes/outside-the-box-1126/deliverables/demo/cpu-test-20261127-002931/", "verified", "Folder names checked only.")

corr += [
 "'27B SFT+GRPO PQ reward (G7, best) 0.538': numbers are right, but it is the better of two seeds and an early stop (429 of 800 steps, wall time). Seed 43 (G7r) = 0.525 | 250/87/134; G7 continued to 800 steps (G7b) = 0.524 | 253/86/131. Honest headline: 27B RL lands at 0.52-0.54 vs 0.49-0.50 for SFT.",
 "'81 never found; after more SFT 48 remain': 48 of the ORIGINAL 81 remain (31 slivers + 17 whole), but more SFT newly loses 24 nuclei the start had found, so its own never-hit count is 72 (33 slivers + 39 whole), vs 81 (40 + 41). Resampling the same start with another seed already 'rescues' 24 of the 81, so most of the 33 rescued is sampling noise. Union 0.789 -> 0.812 is inside the 0.039 noise bar.",
 "'7 touching, 5 faint, 5 elongated/at edge' for the 17 whole stuck nuclei: no file or note records this split (unverified, apparently by eye). nuclei.csv flags, overlapping: 10 touch a neighbour, 10 are cut by the crop edge, 7 have low contrast, 10 are near misses (best box IoU 0.3-0.5).",
 "'An extra box is a hit ~30% / false alarm ~70%': recomputed on MoNuSeg validation samples it is 0.35 / 0.65 (9B start) and 0.33 / 0.67 (27B start); the 0.30 / 0.70 in the mentor report was measured on 27B mixed-data training rollouts (0.18 / 0.82 on the October MoNuSeg rollouts). 'About one in three' is the safest wording; PQ's break-even is 0.31-0.33, so the extra box is at break-even, not far below it.",
 "'RL gains +0.02 to +0.04 PQ': per run vs its SFT start they are +0.018 (9B PQ), +0.019 (9B PQ+count), +0.037 (best 9B arm, selected), +0.045 and +0.032 (27B PQ, two seeds), +0.004 (27B PQ+count). Crop-bootstrap CIs exclude 0 for both 27B PQ seeds and include 0 for 9B PQ and PQ+count.",
 "'Adding a count term keeps coverage' holds (0.786 / 0.828), but at 27B the count arm gives no PQ gain (0.498 vs 0.493) and no FP drop (114 vs 105): coverage is kept by giving up the precision gain.",
 "Pooled SQ for 27B SFT start is 0.7465 (prints as 0.746 or 0.747 depending on rounding); not a real difference.",
]
json.dump(dict(generated="2026-12-03", rows=rows, corrections=corr, computed="computed.json"), open(HERE / "ledger.json", "w"), indent=1, ensure_ascii=False)
esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
md = ["# Evidence ledger, final talk (built 2026-12-03)", "",
      "All numbers are on the 64 validation crops (384 nuclei, 4 patients) unless a row says otherwise. No test data was opened.",
      "Recomputed rows come from `build_ledger.py` (raw output in `computed.json`); cited rows name the file and heading.", "",
      "## Corrections to the fact pack", ""] + [f"{i}. {c}" for i, c in enumerate(corr, 1)] + ["", "## Ledger", "",
      "| key | label | value | source | status | note |", "|---|---|---|---|---|---|"]
md += [f"| {esc(r['key'])} | {esc(r['label'])} | {esc(r['value'])} | {esc(r['source'])} | {r['status']} | {esc(r['note'])} |" for r in rows]
(HERE / "LEDGER.md").write_text("\n".join(md) + "\n")
print(len(rows), "rows;", sum(r["status"] == "differs" for r in rows), "differ;", sum(r["status"] == "unverified" for r in rows), "unverified")
print("\n".join(corr))
