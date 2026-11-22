# Databricks notebook source
# MAGIC %md
# MAGIC # 17 · NuNext: does sampling ever find the nuclei that greedy decoding misses?
# MAGIC
# MAGIC GRPO can only reinforce what its rollouts contain. Three rounds of GRPO (20 runs, rewards F1 / F-beta / box IoU /
# MAGIC PQ) moved precision against recall but never raised PQ. If the 8 temperature samples of an image rarely contain a
# MAGIC nucleus that greedy decoding missed, there is nothing to reinforce, whatever the reward.
# MAGIC
# MAGIC Compared on fold 3 with capped matching (box model, no training):
# MAGIC - greedy, one view (from the SFT run's eval-final; recall about 0.82)
# MAGIC - one temperature sample (pooled over the 8 samples): what a single GRPO rollout looks like
# MAGIC - the union of 8 temperature samples of the same view (`votes >= 1`): what a GRPO group can contain
# MAGIC - the union of the 8 D4 views, greedy (from notebook 15; recall about 0.92)
# MAGIC
# MAGIC Reading: sample union close to greedy and far below the D4 union means GRPO has no signal for missed nuclei; make
# MAGIC rollouts more diverse (views inside a group, higher temperature). Sample union close to the D4 union means the
# MAGIC signal exists and the problem is credit assignment (one scalar reward for about 25 nuclei).
# MAGIC 8×H100, about 20 minutes per temperature on all of fold 3.

# COMMAND ----------

# MAGIC %pip install -q setuptools==75.8.0 wheel==0.45.1 torch==2.8.0 torchvision==0.23.0

# COMMAND ----------

import os
os.environ["SAM2_BUILD_CUDA"] = "0"

# COMMAND ----------

# MAGIC %pip install -q --no-build-isolation -r ../../requirements-databricks.txt scipy==1.15.3

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import os, sys, json
sys.path.insert(0, os.getcwd())
import dbx_common as dbx
dbx.configure_environment()
import nunext_common as nx
import torch

BOX_RUN = "nunext-sft-nsft-box-20261113-085309"
TTA_RUN = "nunext-eval-tta-nsft-box-20261113-085309-20261119-232938"   # notebook 15
TEMPERATURES = [1.0, 1.5]           # 1.0 is what GRPO sampled with
SAMPLES = 8                         # GRPO group size
MAX_NEW_TOKENS = 1536
BATCH_SIZE = 32                     # generated sequences per batch = 4 images x 8 samples
LIMIT = None                        # e.g. 512 for a quick check

GPUS = max(torch.cuda.device_count(), 1)
print("visible GPUs:", GPUS)
nx.ensure_dataset()
fold3 = nx.manifests(nx.VALIDATION_FOLDS)
manifest_args = [a for m in fold3 for a in ("--manifest", m)]
launcher = ["-m", "nucleus_rl.nunext.launch", "--nproc", str(GPUS), "--"] if GPUS > 1 else []

from nucleus_rl.nunext.data import read_manifests
from nucleus_rl.nunext.rescore import rescore
rows = read_manifests(fold3, LIMIT)
ids = {row["id"] for row in rows}


def load_records(run, sub="eval-final"):
    local = dbx.local_root() / "exploration" / run / "predictions.jsonl"
    if not local.is_file():
        parts = ("runs", run, sub, "predictions.jsonl") if sub else ("runs", run, "predictions.jsonl")
        dbx.volume().download(dbx.remote(*parts), local)
    records = [json.loads(line) for line in local.read_text().splitlines() if line.strip()]
    return [r for r in records if r["id"] in ids]

# COMMAND ----------

# MAGIC %md ## References: greedy one view, greedy union of the 8 D4 views

# COMMAND ----------

greedy = rescore(load_records(BOX_RUN), rows)["capped"]
tta_union = rescore(load_records(TTA_RUN, sub=None), rows)["tta_vote_sweep"]["1"]["capped"]
print(f"greedy, one view       P {greedy['micro_precision']:.3f}  R {greedy['micro_recall']:.3f}")
print(f"D4 union (>= 1 of 8)   P {tta_union['micro_precision']:.3f}  R {tta_union['micro_recall']:.3f}")

# COMMAND ----------

# MAGIC %md ## Temperature samples of the unrotated image

# COMMAND ----------

model = nx.ensure_run_model(dbx.remote("runs", BOX_RUN))
sampled = {}
for temperature in TEMPERATURES:
    local, remote = dbx.new_run_dirs(f"nunext-eval-samples{SAMPLES}-t{temperature:g}-{BOX_RUN.replace('nunext-sft-', '')}")
    argv = [*launcher, "-m", "nucleus_rl.nunext.evaluate", "--model", model, "--output", local, *manifest_args,
            "--bins", str(nx.SFT_SETTINGS["bins"]), "--image-size", str(nx.SFT_SETTINGS["image_size"]),
            "--radius", str(nx.SFT_SETTINGS["radius"]), "--max-new-tokens", str(MAX_NEW_TOKENS),
            "--batch-size", str(BATCH_SIZE), "--box-tokens", "--samples", str(SAMPLES),
            "--temperature", str(temperature), "--min-votes", "1"]
    if LIMIT:
        argv += ["--limit", str(LIMIT)]
    dbx.run_cli(argv, local, remote)
    sampled[temperature] = json.loads((local / "summary.json").read_text())

# COMMAND ----------

print(f"{'':34} {'P':>6} {'R':>6} {'F1':>6}")
print(f"{'greedy, one view':34} {greedy['micro_precision']:6.3f} {greedy['micro_recall']:6.3f} {greedy['micro_f1']:6.3f}")
for temperature, s in sampled.items():
    one, union = s["single_output_capped"], s["tta_vote_sweep"]["1"]["capped"]
    half = s["tta_vote_sweep"][str(max(1, SAMPLES // 2))]["capped"]
    print(f"{f'T={temperature:g}: one sample':34} {one['micro_precision']:6.3f} {one['micro_recall']:6.3f} {one['micro_f1']:6.3f}")
    print(f"{f'T={temperature:g}: union of {SAMPLES} samples':34} {union['micro_precision']:6.3f} {union['micro_recall']:6.3f} {union['micro_f1']:6.3f}")
    print(f"{f'T={temperature:g}: >= {SAMPLES // 2} of {SAMPLES} samples':34} {half['micro_precision']:6.3f} {half['micro_recall']:6.3f} {half['micro_f1']:6.3f}")
    print(f"{'':34} invalid images {s['invalid']}, mean tokens per image (all samples) {s['mean_tokens']}")
print(f"{'D4 union of 8 greedy views':34} {tta_union['micro_precision']:6.3f} {tta_union['micro_recall']:6.3f} {tta_union['micro_f1']:6.3f}")
