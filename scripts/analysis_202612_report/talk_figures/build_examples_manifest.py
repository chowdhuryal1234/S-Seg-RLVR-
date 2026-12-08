"""Assemble examples_manifest.json from the per-figure parts.  /Users/conny/miniconda3/bin/python build_examples_manifest.py"""
import json
from pathlib import Path
from PIL import Image
F = Path(__file__).resolve().parent
L = lambda n: json.load(open(F / n))
sel = L("selection.json")
short = lambda r: dict(id=r["id"], n_true_nuclei=r["n_gt"], base_valid=r["base_valid"], mean_abs_pq_distance_from_model_means=r["mean_abs_dist"],
                       per_model={k: dict(pq=v["pq"], tp=v["tp"], fp=v["fp"], fn=v["fn"]) for k, v in r["models"].items()})
by = {r["id"]: r for r in sel["all"]}
man = dict(
    made="2026-12-03", data="64 MoNuSeg validation crops (384 nuclei); no test data read",
    style=dict(hit="#19e36b", false_alarm="#ff5a1f", missed="#ffe14d", gt_outline="#ffffff", pipeline_boxes="#35d0ff", background="#fbfaf6", font="Helvetica Neue (Inter not installed)"),
    scripts=["ex_common.py", "select_crop.py", "make_e1.py", "make_e2.py", "make_e3.py", "make_e4.py", "build_examples_manifest.py"],
    e1_selection=dict(
        rule="5-8 true nuclei; crop PQ order base < Fable < 9B SFT < 9B SFT+RL; box-level hit/false-alarm counts equal the logged mask-level tp/fp for all 6 model panels; base answer valid; then smallest mean |crop PQ - model mean PQ|",
        dataset_mean_pq={k: round(v, 3) for k, v in sel["means"].items()},
        n_crops_box_counts_equal_mask_counts_all_6=sel["n_agree"], n_crops_with_9b_order=sel["n_order5"],
        chosen=short(by["TCGA-AR-A1AS-01Z-00-DX1_x256_y128"]),
        runner_ups=[dict(why_not="meets counts+order, but 9B base answer is invalid and every trained model scores 0.72-0.75 (far above its mean)", **short(by["TCGA-G9-6363-01Z-00-DX1_x640_y384"])),
                    dict(why_not="base (0.27) beats Fable (0.09) on this crop; used as secondary example e1b because RL removes both SFT false alarms", **short(by["TCGA-G9-6363-01Z-00-DX1_x384_y384"])),
                    dict(why_not="Fable finds nothing (0.00 < base 0.11); 27B RL equals 27B SFT", **short(by["TCGA-AR-A1AS-01Z-00-DX1_x640_y0"]))]),
    e1=L("e1_manifest_part.json"), e2=L("e2_manifest_part.json"), e3=L("e3_manifest_part.json"), e4=L("e4_manifest_part.json"),
    captions={
        "e1_same_crop_models.png": "One validation crop (6 nuclei), five answers. Green box = hit, orange box = false alarm, yellow outline = missed nucleus. Crop PQ: base 0.09, Fable 0.24, 9B SFT 0.35, 9B SFT+RL 0.36.",
        "e1_same_crop_27b.png": "Same crop, 27B model. RL drops the false alarm and also one correct box (PQ 0.586 before and after).",
        "e1b_rl_removes_false_alarms.png": "Second crop (8 nuclei): after RL the 9B keeps its 5 hits and writes neither of the 2 false alarms (crop PQ 0.52 to 0.56).",
        "e2_grpo_group.png": "Eight sampled answers of the 9B SFT model for one crop. Score = box-level detection quality RQ = TP/(TP+FP/2+FN/2); an illustration of the reward, training used mask-level PQ after SAM.",
        "e3_stuck_examples.png": "Six nuclei never boxed in 16 tries, before or after more SFT (yellow = target, white = other true nuclei). 64x64 px windows.",
        "e4_pipeline_*.png": "Raw crop; the 9B SFT model's 8 boxes and points; the 7 masks frozen SAM2.1-tiny produced from them (real SAM output; crop PQ 0.73, above the 0.45 mean)."},
    sizes={p.name: Image.open(p).size for p in sorted(F.glob("e*.png"))})
json.dump(man, open(F / "examples_manifest.json", "w"), indent=1)
print(json.dumps(man["sizes"]))
