# Nucleus segmentation demo

An H&E image goes in. Out come the nucleus outlines, an instance map and a count.

The demo runs the same pipeline the experiments evaluate, unchanged:

1. A Qwen VLM reads each 128 px tile and writes up to 8 objects (a box and an interior point). The VLM is the base model merged with the rank-16 SFT LoRA, with an optional GRPO LoRA on top.
2. A frozen SAM2.1-tiny turns each object into a mask.
3. Images larger than 128 px are cut into tiles at stride 96 and stitched with `scripts/stitch_eval.py`.

## Run

You need a CUDA GPU, `transformers`, `peft`, the base weights and the adapters.

```bash
python -I -B scripts/demo/demo_segment.py \
  --image IMAGE.png --output NEW_DIR --model 9b --revision <base model revision> \
  --init-adapter <SFT adapter or checkpoint dir> [--eval-adapter <GRPO adapter dir>] \
  --sam-checkpoint sam2.1_hiera_tiny.pt --batch-tiles 16
```

Options:

- `--samples 16 --vote-bar M` switches to SFT+voting. The demo samples 16 answers per tile and keeps the boxes that at least M answers agree on (`vote_cluster.py`).
- `--completions FILE` replays saved answers on CPU without the VLM. A run's own `completions.jsonl` replays it.

## Outputs

`NEW_DIR` must be new or empty. The demo writes:

- `overlay.png`: the outlines and the count;
- `instances.png` and `instances.npy`: the instance map;
- `completions.jsonl`;
- `result.json`: the count, every object, the adapters with their sha256, the decoding settings and the timings.

## Tests

From the repository root, on CPU, in a few seconds:

```bash
python -I -B tests/test_demo_geometry.py
```

Two tests are skipped unless `DEMO_STITCH_DIR` and `DEMO_ANALYSIS_DIR` point to the local data and analysis folders.

## Limitations

- The model writes at most 8 objects per tile, so dense tiles are undercounted.
- It has only been trained and validated on MoNuSeg H&E.
- The demo refuses paths that look like the official MoNuSeg test set.
- This is a research prototype, not a clinical tool.
