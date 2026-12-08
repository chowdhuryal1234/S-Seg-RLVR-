#!/usr/bin/env python3
"""Nucleus segmentation demo: an H&E image in, instance outlines and a nucleus count out.

Purpose: run the project's evaluated pipeline on one image, unchanged. A Qwen VLM (base merged with a rank-16 SFT
  LoRA, optionally a GRPO LoRA on top) reads a 128x128 crop and writes up to 8 objects (box + interior point on a
  0-1000 grid); a frozen SAM2.1-tiny turns each object into a mask; overlaps go to the highest mask probability.
  Larger images are cut into 128 px tiles at stride 96 (prepare_stitch_eval.positions), merged by stitch_eval.stitch.
  --samples K --vote-bar M (SFT+voting): K answers per tile at T=1, clustered as the voting analysis did
  (vote_cluster.py); clusters with >= M votes prompt SAM with their median box and median point.
CLI (GPU: CUDA, transformers, peft, base weights in the HF cache):
    python -I -B scripts/demo/demo_segment.py --image IMG --output NEW_DIR --model 9b|27b --revision SHA40 \
        --init-adapter SFT_DIR [--eval-adapter GRPO_DIR] --sam-checkpoint sam2.1_hiera_tiny.pt \
        [--mode auto|crop|tiles] [--samples K --vote-bar M] [--batch-tiles B] [--device cpu|cuda] [--code REPO]
  CPU replay without the VLM: add --completions FILE, .jsonl rows {"id": TILE_ID, "text": ANSWER} (or "texts": [K
  answers] with --samples K), or any other file holding one answer for a one-tile image. TILE_ID = image stem for a
  crop, STEM_x<X>_y<Y> for a tile (the validation-manifest ids), so a run's or this demo's completions.jsonl replays.
Inputs: --image PNG/JPG/TIF, RGB or RGBA (alpha dropped as in data preparation), >= 128x128. Frame and min/max
  pixels come from the adapters' coordinate_config.json (normalized1000 only; SFT and GRPO adapter must agree, and
  the GRPO adapter must name the SFT adapter's sha256). Adapter weights are needed only when the VLM runs. --device:
  SAM device (cpu float32, as in the logged evaluations; the VLM always uses CUDA). --code: nucleus_rl repo, read-only.
Outputs in --output (new or empty; nothing is overwritten): overlay.png (x4 for a crop; instance outlines in distinct
  colours; model points as white dots, in tiles mode only those inside the region their tile owns under the stitch
  rule, so one per nucleus; the count); instances.png (16-bit) and instances.npy (int32): 0 = background, 1..count;
  completions.jsonl (replayable); tiles/ (the tiles the VLM saw); result.json (count; objects with box and point in
  image pixels, tile, votes, final instance; tiles; model; adapters with sha256; prompt; decoding; SAM; timings;
  limitations); failure.json if a run fails after creating --output.
Limitations: <= 8 objects per 128 px tile (dense tiles are undercounted); nuclei cut by tile borders are merged by the
  stitch rule; trained and validated only on MoNuSeg H&E; a research prototype, not a clinical device. --batch-tiles
  B > 1 is faster, but bf16 rounding can differ from the one-tile evaluation path (B = 1). Sealed test set refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True  # importing the project code must never write __pycache__ into it

HERE = Path(__file__).resolve().parent
DEFAULT_CODE = str(HERE.parents[1])  # this repository (scripts/demo/ -> root)
MODELS = {"9b": "Qwen/Qwen3.5-9B", "27b": "Qwen/Qwen3.6-27B"}
SAM_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"  # SAM2.1-tiny of every run
CROP, STRIDE, MAX_OBJECTS, FRAME, PROMPT_SIZE = 128, 96, 8, "normalized1000", (1000, 1000)
SEALED = ("monusegtestdata", "testing_data")  # official MoNuSeg test set: sealed for one final evaluation
DECODING = {"greedy": "model.generate(**inputs, do_sample=False, max_new_tokens, use_cache=True) as sft.evaluate_"
                      "policy; --batch-tiles B > 1 stacks B tiles per call",
            "vote": "T=1, top_p=1, top_k=0, seed*1000003+tile index, as support_eval.py; vote_cluster.cluster (box IoU"
                    " > 0.5), median box, median member point clipped into the box"}
LIMITATIONS = [
    "The model writes at most 8 objects per 128 px tile, so tiles with more than 8 nuclei are undercounted; an answer "
    "breaking the format (e.g. 9+ objects) is rejected whole, as in evaluation (tiles[].answers_valid).",
    "Nuclei cut by tile borders are merged by the stitch rule (stitch_eval.stitch): an instance is kept only by the "
    "tile owning its centroid; one overlapping an earlier instance by >= 20% of its area extends it.",
    "Trained and validated only on MoNuSeg 2018 H&E (official 30 training images; validation = 4 held-out patients); "
    "accuracy on other tissues, stains, scanners or magnifications is unknown. Counts include false positives.",
    "This is a research prototype, not a clinical device.",
]


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True, help="new or empty directory")
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--revision", required=True, help="40-hex Hugging Face commit of the base model")
    p.add_argument("--init-adapter", required=True, help="SFT adapter directory, merged into the base")
    p.add_argument("--eval-adapter", help="GRPO adapter directory, applied on top of the merged SFT model")
    p.add_argument("--sam-checkpoint", required=True)
    p.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="SAM device (the VLM needs CUDA)")
    p.add_argument("--mode", choices=("auto", "crop", "tiles"), default="auto")
    p.add_argument("--samples", type=int, help="K sampled answers per tile at T=1, voted (needs --vote-bar)")
    p.add_argument("--vote-bar", type=int, help="keep clusters drawn by at least M of the K answers")
    p.add_argument("--completions", help="replay recorded answers instead of running the VLM")
    p.add_argument("--max-new-tokens", type=int, default=1024, help="greedy evaluation: 1024; k=16 analysis: 512")
    p.add_argument("--batch-tiles", type=int, default=1, help="greedy only: tiles per generate call")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--code", default=DEFAULT_CODE, help="repository with nucleus_rl/ and scripts/")
    args = p.parse_args(argv)
    k, m = args.samples, args.vote_bar
    if (k is None) != (m is None) or (k is not None and not 1 <= m <= k):
        p.error("--samples K and --vote-bar M go together, with 1 <= M <= K")
    if args.max_new_tokens < 1 or args.batch_tiles < 1 or (args.samples and args.batch_tiles != 1):
        p.error("need --max-new-tokens >= 1 and --batch-tiles >= 1 (greedy only)")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        p.error("--revision must be a 40-hex commit (no network lookups)")
    return args


def load_image(path):
    from PIL import Image
    with Image.open(path) as source:
        if source.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected an RGB or RGBA image, got PIL mode {source.mode}")
        mode, image = source.mode, source.convert("RGB")
    if min(image.size) < CROP:
        raise ValueError(f"Image is {image.size[0]}x{image.size[1]}; both sides must be >= {CROP}")
    return image, mode


def tile_grid(size, mode, stem):
    """(mode, tile_x, tile_y, [(tile_id, x, y)]) in row-major order, as prepare_stitch_eval writes tiles."""
    from scripts.prepare_stitch_eval import positions
    mode = ("crop" if size == (CROP, CROP) else "tiles") if mode == "auto" else mode
    if mode == "crop" and size != (CROP, CROP):
        raise ValueError("--mode crop needs a 128x128 image (the training crop size); use --mode tiles")
    if mode == "crop":
        return mode, [0], [0], [(stem, 0, 0)]
    xs, ys = positions(size[0], CROP, STRIDE), positions(size[1], CROP, STRIDE)
    return mode, xs, ys, [(f"{stem}_x{x}_y{y}", x, y) for y in ys for x in xs]


def recorded_answers(path, tile_ids, samples):
    """{tile_id: [answer text, ...]} from --completions: one text per tile, or K with --samples K."""
    path = Path(path)
    if path.suffix != ".jsonl":
        if len(tile_ids) != 1 or samples:
            raise ValueError("A plain-text --completions file holds one greedy answer for a one-tile image")
        return {tile_ids[0]: [path.read_text()]}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id, key, answers = {row["id"]: row for row in rows}, ("texts" if samples else "text"), {}
    for tile_id in tile_ids:
        texts = by_id.get(tile_id, {}).get(key) if samples else [by_id.get(tile_id, {}).get(key)]
        if not isinstance(texts, list) or len(texts) != (samples or 1) or not all(isinstance(t, str) for t in texts) \
                or sum(row["id"] == tile_id for row in rows) != 1:
            raise ValueError(f"{path}: tile {tile_id} needs one row with {samples or 1} answer text(s) in {key!r}")
        answers[tile_id] = texts
    return answers


def adapter_contract(args, need_weights):
    """Coordinate contract from coordinate_config.json; refuses anything the evaluated pipeline did not use."""
    from nucleus_rl.training_budget import file_digest

    def read(path):
        path = Path(path)
        config, weights = json.loads((path / "adapter_config.json").read_text()), path / "adapter_model.safetensors"
        if need_weights and not weights.is_file():
            raise FileNotFoundError(weights)
        if (config.get("base_model_name_or_path") != MODELS[args.model]
                or config.get("revision") not in (None, args.revision)):
            raise ValueError(f"{path} was not trained on {MODELS[args.model]}@{args.revision}")
        marker = path / "sft_checkpoint.json"  # an SFT checkpoint's manifest records its weights' sha256
        sha = (file_digest(weights) if weights.is_file() else json.loads(marker.read_text())["files"][
            "adapter_model.safetensors"] if marker.is_file() else None)
        return {"path": str(path.resolve()), "lora_rank": config.get("r"), "adapter_sha256": sha,
                "sha256_source": "file" if weights.is_file() else "sft_checkpoint.json" if sha else None,
                "coordinate_config": json.loads((path / "coordinate_config.json").read_text())}

    init = read(args.init_adapter)
    contract = init["coordinate_config"]
    if contract.get("coordinate_frame") != FRAME or contract.get("prompt_style", "schema") != "schema":
        raise ValueError(f"Only {FRAME} adapters with the schema prompt are supported, got {contract}")
    if not all(isinstance(contract.get(k), int) and contract[k] > 0 for k in ("min_pixels", "max_pixels")):
        raise ValueError("coordinate_config.json needs positive integer min_pixels and max_pixels")
    evaluated = read(args.eval_adapter) if args.eval_adapter else None
    if evaluated:
        other = evaluated["coordinate_config"]
        for key in ("coordinate_frame", "prompt_style", "min_pixels", "max_pixels"):
            if other.get(key) != contract.get(key):
                raise ValueError(f"--eval-adapter {key}={other.get(key)!r} differs from --init-adapter's")
        if init["adapter_sha256"] and other.get("init_adapter_sha256") != init["adapter_sha256"]:
            raise ValueError("--eval-adapter was trained from a different SFT adapter than --init-adapter")
        evaluated["init_sha256_check"] = "matches --init-adapter" if init["adapter_sha256"] else "not checked"
    if need_weights:  # the project's own check, as support_eval.py runs it
        from nucleus_rl.grpo import check_init_adapter
        check_init_adapter(SimpleNamespace(init_adapter=args.init_adapter, model=MODELS[args.model],
                                           revision=args.revision, coordinate_frame=FRAME,
                                           min_pixels=contract["min_pixels"], max_pixels=contract["max_pixels"]))
    return {"init": init, "eval": evaluated, "min_pixels": contract["min_pixels"], "max_pixels": contract["max_pixels"]}


def model_answers(args, contract, tiles, tile_dir):
    """VLM answers per tile: greedy as sft.evaluate_policy, K samples as scripts/support_eval.py."""
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import GenerationConfig
    from nucleus_rl.evaluate import assert_processed_dimensions, prepare_coordinate_rows
    from nucleus_rl.grpo import end_token_ids, repeat_inputs
    from nucleus_rl.grpo_rewards import completion_lengths
    from nucleus_rl.sft import inference_inputs, load_model
    from nucleus_rl.sft_data import sft_prompt_messages

    model, processor = load_model(SimpleNamespace(model=MODELS[args.model], revision=args.revision, seed=args.seed,
                                                  min_pixels=contract["min_pixels"], max_pixels=contract["max_pixels"]))
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=False).merge_and_unload()
    if args.eval_adapter:
        model = PeftModel.from_pretrained(model, args.eval_adapter, is_trainable=False)
    model.requires_grad_(False)
    model.eval()
    eos_ids = end_token_ids(model, processor)
    pad_id = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else eos_ids[0]
    sampling = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                                max_new_tokens=args.max_new_tokens, eos_token_id=eos_ids, pad_token_id=pad_id,
                                use_cache=True)
    rows = prepare_coordinate_rows([{"id": t, "image_path": str(tile_dir / f"{t}.png")} for t, _, _ in tiles],
                                   processor, FRAME)
    if any(not contract["min_pixels"] <= r["processed_width"] * r["processed_height"] <= contract["max_pixels"]
           for r in rows):
        raise ValueError("The processor did not apply the adapter's min/max pixels")
    answers, prefixes, processed, unfinished, step = {}, set(), set(), 0, (1 if args.samples else args.batch_tiles)
    on_device = lambda d: {k: v.to(model.device) if hasattr(v, "to") else v for k, v in d.items()}  # noqa: E731
    for start in range(0, len(rows), step):
        chunk, batch = rows[start:start + step], []
        for row in chunk:
            with Image.open(row["image_path"]) as source:
                image = source.convert("RGB")
            prefix, inputs = inference_inputs(processor, {"image": image, "messages": sft_prompt_messages(
                row["prompt_width"], row["prompt_height"], coordinate_mode=FRAME, max_objects=MAX_OBJECTS)})
            assert_processed_dimensions(processor, inputs, row)
            prefixes.add(hashlib.sha256(prefix.encode()).hexdigest())
            processed.add((row["processed_width"], row["processed_height"]))
            batch.append(inputs)
        if len({b["input_ids"].shape[1] for b in batch}) != 1:  # same-size tiles: same length, no padding needed
            raise ValueError("Tile prompts differ in length; use --batch-tiles 1")
        length = batch[0]["input_ids"].shape[1]
        inputs = batch[0] if len(batch) == 1 else {k: torch.cat([b[k] for b in batch]) for k in batch[0]}
        with torch.inference_mode():
            if args.samples:  # one tile, K samples, seeded per tile index exactly as support_eval.py
                torch.manual_seed(args.seed * 1_000_003 + start)
                torch.cuda.manual_seed_all(args.seed * 1_000_003 + start)
                generated = model.generate(**on_device(repeat_inputs(inputs, args.samples)), generation_config=sampling)
                sampled = generated[:, length:].cpu().tolist()
                lengths = completion_lengths(sampled, eos_ids)
                unfinished += sum(not finished for _, finished in lengths)
                answers[chunk[0]["id"]] = processor.batch_decode(
                    [tokens[:n] for tokens, (n, _) in zip(sampled, lengths)], skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)
            else:  # greedy: the call sft.evaluate_policy makes (B tiles stacked when --batch-tiles B > 1)
                generated = model.generate(**on_device(inputs), do_sample=False, max_new_tokens=args.max_new_tokens,
                                           use_cache=True)
                texts = processor.batch_decode(generated[:, length:], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)
                answers.update({row["id"]: [text] for row, text in zip(chunk, texts)})
    info = {"source": "model", "rendered_prompt_sha256": sorted(prefixes), "processed_size": sorted(processed),
            "eos_token_ids": eos_ids, "pad_token_id": pad_id, "gpu": torch.cuda.get_device_name()}
    return answers, {**info, "unfinished_samples": unfinished} if args.samples else info


def tile_objects(texts, tile_size, vote_bar):
    """SAM prompts (tile pixels), per-object extras and per-answer validity from one or K answer texts."""
    from nucleus_rl.evaluate import objects_to_original
    from nucleus_rl.rewards import ObjectPrompt, parse_completion
    parsed = [parse_completion(t, width=PROMPT_SIZE[0], height=PROMPT_SIZE[1], max_objects=MAX_OBJECTS) for t in texts]
    converted = [objects_to_original(p.objects, PROMPT_SIZE, tile_size)[0] if p.valid else () for p in parsed]
    valid = [p.valid for p in parsed]
    if vote_bar is None:  # greedy: exactly the evaluator's prompts (evaluate.ArtifactScorer.score)
        return list(converted[0]), [{} for _ in converted[0]], valid
    if str(HERE) not in sys.path:
        sys.path.append(str(HERE))
    from vote_cluster import cluster, fused_point
    points = [list(obj.point) for answer in converted for obj in answer]
    kept = [c for c in cluster([[list(o.box) for o in answer] for answer in converted]) if c["votes"] >= vote_bar]
    prompts = [ObjectPrompt(box=tuple(c["box"]), point=tuple(fused_point(c["box"], [points[i] for i in c["members"]])))
               for c in kept]
    return prompts, [{"votes": c["votes"]} for c in kept], valid


def draw_overlay(image, labels, points, count, output):
    """Each instance's inner outline in its own colour (golden-ratio hues); model points as white dots."""
    import colorsys
    import numpy as np
    from PIL import Image, ImageDraw
    scale = max(1, 512 // max(image.size))
    big = labels.repeat(scale, 0).repeat(scale, 1)
    pad = np.pad(big, 1)
    edge = (big > 0) & ((pad[:-2, 1:-1] != big) | (pad[2:, 1:-1] != big) | (pad[1:-1, :-2] != big)
                        | (pad[1:-1, 2:] != big))
    palette = np.array([(0, 0, 0)] + [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(i * 0.618034 % 1, .9, 1))
                                      for i in range(1, int(labels.max()) + 1)], dtype=np.uint8)
    rgb = np.asarray(image.resize((image.width * scale, image.height * scale), Image.NEAREST)).copy()
    rgb[edge] = palette[big[edge]]
    out = Image.fromarray(rgb)
    draw = ImageDraw.Draw(out)
    for x, y in points:
        draw.rectangle([x * scale - 1, y * scale - 1, x * scale + 1, y * scale + 1], fill=(255, 255, 255))
    draw.rectangle([0, 0, 96, 13], fill=(0, 0, 0))
    draw.text((3, 1), f"{count} nucle{'us' if count == 1 else 'i'}", fill=(255, 255, 255))
    out.save(output / "overlay.png")


def run(args, image, input_mode, mode, xs, ys, tiles, contract, recorded, output, sam, started):
    import numpy as np
    from PIL import Image
    from nucleus_rl.segmenter import FrozenSAM2
    from nucleus_rl.sft_data import sft_prompt_messages
    from nucleus_rl.training_budget import file_digest
    from scripts.stitch_eval import owned_ranges, stitch

    timings, crops, clock = {}, {}, time.monotonic()
    (output / "tiles").mkdir()
    for tile_id, x, y in tiles:
        crops[tile_id] = image.crop((x, y, x + CROP, y + CROP))
        crops[tile_id].save(output / "tiles" / f"{tile_id}.png")
    answers, source = model_answers(args, contract, tiles, output / "tiles") if recorded is None else (recorded, {
        "source": "recorded", "file": str(Path(args.completions).resolve()),
        "file_sha256": file_digest(args.completions)})
    with (output / "completions.jsonl").open("w") as stream:
        for tile_id, _, _ in tiles:
            text = {"texts": answers[tile_id]} if args.samples else {"text": answers[tile_id][0]}
            stream.write(json.dumps({"id": tile_id, **text}) + "\n")
    timings["answers_seconds"], clock = time.monotonic() - clock, time.monotonic()
    sam = sam or FrozenSAM2(args.sam_checkpoint, args.sam_config, device=args.device)
    if sam.metadata["checkpoint_sha256"] != SAM_SHA256:
        raise ValueError(f"SAM checkpoint {sam.metadata['checkpoint_sha256']} is not the project's SAM2.1-tiny")
    tile_maps, objects, tile_records = {}, [], []
    for tile_id, x, y in tiles:
        prompts, extras, valid = tile_objects(answers[tile_id], crops[tile_id].size, args.vote_bar)
        tile_maps[(x, y)] = sam.predict(crops[tile_id], prompts, image_key=None)  # one set_image per tile
        objects += [{"tile": tile_id, "tile_xy": [x, y], "label_in_tile": index + 1,
                     "box": [obj.box[0] + x, obj.box[1] + y, obj.box[2] + x, obj.box[3] + y],
                     "point": [obj.point[0] + x, obj.point[1] + y], **extra}
                    for index, (obj, extra) in enumerate(zip(prompts, extras))]
        tile_records.append({"id": tile_id, "x": x, "y": y, "answers_valid": valid, "objects": len(prompts),
                             "instances_in_tile": int(np.count_nonzero(np.unique(tile_maps[(x, y)]))),
                             "pixels_sha256": hashlib.sha256(np.asarray(crops[tile_id]).tobytes()).hexdigest()})
    timings["sam_seconds"], clock = time.monotonic() - clock, time.monotonic()
    canvas = tile_maps[(0, 0)] if mode == "crop" else stitch(
        tile_maps, {"crop": CROP, "width": image.width, "height": image.height, "tile_x": xs, "tile_y": ys})
    ids = np.unique(canvas[canvas > 0])  # relabel 1..count, keeping the order (object order for a crop)
    lut = np.zeros(int(canvas.max()) + 1, dtype=np.int32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    labels, count = lut[canvas], len(ids)
    xr, yr = (dict(zip(s, owned_ranges(s, CROP, n))) for s, n in ((xs, image.width), (ys, image.height)))
    for obj in objects:  # final instance covering most of its resolved mask (None: no pixels left); point ownership
        (x, y), (px, py) = obj["tile_xy"], obj["point"]
        values = labels[y:y + CROP, x:x + CROP][tile_maps[(x, y)] == obj["label_in_tile"]]
        obj["instance"] = int(np.bincount(values[values > 0]).argmax()) if (values > 0).any() else None
        obj["point_in_owned_region"] = bool(xr[x][0] <= px < xr[x][1] and yr[y][0] <= py < yr[y][1])
    timings["stitch_seconds"] = time.monotonic() - clock
    if count > 65535:
        raise ValueError("More than 65535 instances do not fit a 16-bit PNG")
    np.save(output / "instances.npy", labels.astype(np.int32), allow_pickle=False)
    Image.fromarray(labels.astype(np.uint16)).save(output / "instances.png")
    draw_overlay(image, labels, [o["point"] for o in objects if o["point_in_owned_region"]], count, output)
    code, kind = Path(args.code).resolve(), "vote" if args.samples else "greedy"
    result = {
        "count": count, "mode": mode,
        "image": {"path": str(Path(args.image).resolve()), "file_sha256": file_digest(args.image),
                  "width": image.width, "height": image.height, "input_mode": input_mode},
        "tiling": {"crop": CROP, "stride": STRIDE, "tile_x": xs, "tile_y": ys, "tiles": len(tiles)},
        "model": {"name": MODELS[args.model], "revision": args.revision, "ran": recorded is None},
        "adapters": {"init": contract["init"], "eval": contract["eval"]},
        "prompt": {"coordinate_frame": FRAME, "min_pixels": contract["min_pixels"],
                   "max_pixels": contract["max_pixels"], "max_objects": MAX_OBJECTS,
                   "messages": sft_prompt_messages(*PROMPT_SIZE, coordinate_mode=FRAME, max_objects=MAX_OBJECTS)},
        "answers": source, "decoding": {
            "kind": kind, "how": DECODING[kind], "max_objects_per_tile": MAX_OBJECTS, "samples": args.samples,
            "vote_bar": args.vote_bar, **({"max_new_tokens": args.max_new_tokens, "seed": args.seed,
                                          "batch_tiles": args.batch_tiles} if recorded is None
                                         else {"generation": "unknown (answers replayed from --completions)"})},
        "sam": {**sam.verify_unchanged(), "device": sam.device}, "objects": objects, "tiles": tile_records,
        "timings": {**timings, "total_seconds": time.monotonic() - started},
        "code": {"path": str(code), "source_commit": (code / "SOURCE_COMMIT").read_text().strip()
                 if (code / "SOURCE_COMMIT").is_file() else None},
        "arguments": vars(args), "limitations": LIMITATIONS,
    }
    (output / "result.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"count {count} ({mode}, {len(tiles)} tile(s), {len(objects)} objects) -> {output}")
    return result


def main(argv=None, sam=None):
    """CLI entry point. Tests may pass an already built FrozenSAM2 as `sam` to avoid reloading it."""
    started = time.monotonic()
    args = parse_args(argv)
    text = str(Path(args.image).resolve()).lower()  # the official MoNuSeg test set is sealed: never segment it
    if any(word in text for word in SEALED) or ("/rlvr/rlvr/data/" in text and "test" in text):
        raise SystemExit(f"Refusing {args.image}: it looks like part of the sealed MoNuSeg test set")
    output = Path(args.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f"{output} exists and is not empty; choose a new output directory")
    sys.path[:] = [str(Path(args.code).resolve())] + [p for p in sys.path if p != str(Path(args.code).resolve())]
    if args.completions is None:  # fail before writing anything when the VLM cannot run here
        import importlib.util
        import torch
        if not torch.cuda.is_available() or not all(importlib.util.find_spec(m) for m in ("transformers", "peft")):
            raise SystemExit("Running the VLM needs CUDA, transformers and peft; use --completions to replay on CPU")
    image, input_mode = load_image(args.image)
    mode, xs, ys, tiles = tile_grid(image.size, args.mode, Path(args.image).stem)
    contract = adapter_contract(args, need_weights=args.completions is None)
    recorded = recorded_answers(args.completions, [t[0] for t in tiles], args.samples) if args.completions else None
    output.mkdir(parents=True, exist_ok=True)
    try:
        return run(args, image, input_mode, mode, xs, ys, tiles, contract, recorded, output, sam, started)
    except Exception as error:
        (output / "failure.json").write_text(json.dumps({"error_type": type(error).__name__, "error": str(error)},
                                                        indent=1) + "\n")
        raise


if __name__ == "__main__":
    main()
