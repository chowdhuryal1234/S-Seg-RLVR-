"""e4: the pipeline on one validation crop: raw image -> model's boxes + points -> SAM masks.
Model = 9B SFT start (h1 checkpoint-128 merged; greedy text logged in g6x-9b448c128-pq/before/completions.jsonl).
Masks = real SAM2.1-tiny output re-run locally on CPU from that logged text (demo cpu-test-20261127-002931, check A: counts and PQ equal the log).
    /Users/conny/miniconda3/bin/python make_e4.py"""
import colorsys
import json
from ex_common import *

import sys
CID = sys.argv[1] if len(sys.argv) > 1 else "TCGA-G9-6363-01Z-00-DX1_x0_y0"
SRC = RUNS / "g6x-9b448c128-pq/before/completions.jsonl"
DDIR = DEMO / f"greedy-{CID}"
S = 7
rec = {r["id"]: r for r in jl(SRC)}[CID]
demo_text = jl(DDIR / "completions.jsonl")[0]["text"]
assert demo_text == rec["text"], "demo text differs from the logged greedy text"
rep = json.load(open(DEMO / "report.json"))["A_greedy_sft_start"]
chk = [c for c in rep["crops"] if c["id"] == CID][0]
assert chk["pass"] and chk["tp_fp_fn"] == [rec["tp"], rec["fp"], rec["fn"]]
img, lab, gids, gtb = crop(CID)
valid, boxes, points = parse(rec["text"], lab.shape[0])
inst = np.load(DDIR / "instances.npy")
ids = [int(i) for i in np.unique(inst) if i > 0]
assert len(ids) == rec["pred_count"] and len(boxes) == rec["raw_mask_count"]

upscale(img, S).save(FIGS / "e4_pipeline_raw.png")

pil = upscale(img, S)
d = ImageDraw.Draw(pil)
for b, p in zip(boxes, points):
    rect(d, b, S, CYAN, 6)
    x, y = p[0] * S, p[1] * S
    d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=(20, 18, 30))
    d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=hexrgb(CYAN))
pil.save(FIGS / "e4_pipeline_boxes.png")

base = np.asarray(upscale(img, S)).astype(float)
out = base.copy()
cols = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, 0.85, 1.0)) for h in (0.52, 0.12, 0.33, 0.85, 0.02, 0.62, 0.20, 0.75)]
pm = Image.fromarray(out.astype(np.uint8))
for k, i in enumerate(ids):
    big = np.kron(inst == i, np.ones((S, S), bool))
    a = np.asarray(pm).astype(float)
    a[big] = 0.5 * a[big] + 0.5 * np.array(cols[k % len(cols)])
    pm = Image.fromarray(a.astype(np.uint8))
for k, i in enumerate(ids):
    pm = paint(pm, edge_big(inst == i, S, 4), "#%02x%02x%02x" % cols[k % len(cols)], halo=1)
pm.save(FIGS / "e4_pipeline_masks.png")

objs = json.loads(rec["text"].split("<answer>")[1].split("</answer>")[0])["objects"]
lines = ["<answer>{\"objects\":["] + ["  " + json.dumps(o, separators=(",", ":")) + "," for o in objs[:3]] + ["  ... (%d more)" % (len(objs) - 3), "]}</answer>"]
(FIGS / "e4_answer_text.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
json.dump(dict(crop_id=CID, model="Qwen3.5-9B after SFT (checkpoint 128, the RL start), greedy", text_source=str(SRC),
               mask_source=str(DDIR / "instances.npy"), masks_are_real_sam_output=True, n_boxes=len(boxes), n_masks=len(ids),
               n_true_nuclei=len(gids), logged_tp_fp_fn=[rec["tp"], rec["fp"], rec["fn"]], crop_pq=round(rec["pq"], 3),
               full_answer_text=rec["text"].strip(), size=pm.size), open(FIGS / "e4_manifest_part.json", "w"), indent=1)
print(rec["tp"], rec["fp"], rec["fn"], rec["pq"])
