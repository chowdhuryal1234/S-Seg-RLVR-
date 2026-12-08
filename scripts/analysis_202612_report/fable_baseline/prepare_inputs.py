"""Build the exact model inputs for the Fable baseline: the 448 px image Qwen saw, and the same prompt text.

Run with the project venv plus a side install of transformers 5.7.0 (the version in the comparator runs'
metadata.json), never installed into the project venv:

    TF57=<dir with `pip install --target <dir> transformers==5.7.0`>
    /Users/conny/Desktop/RLVR/S-Seg-RLVR-/.venv/bin/python prepare_inputs.py --transformers-dir $TF57

For each of the 64 validation crops, in manifest order:
  1. Run the Qwen image processor the comparator runs saved (h1-9b-d4-sft448/adapter/processor_config.json:
     Qwen2VLImageProcessor, resample=3 BICUBIC, min_pixels = max_pixels = 200704) on the 128 px crop.
  2. Invert the processor's patch flattening and normalization to recover the 448x448 uint8 image it fed the
     vision tower. Check that every value is an integer to float precision (the resize happens on uint8).
  3. Save it as PNG, reload it, and check (a) the PNG pixels equal the recovered array exactly and (b) feeding
     the PNG back through the same processor yields pixel_values identical to the original crop's.
  4. Write inputs.jsonl with the system and user text from nucleus_rl.sft_data.sft_prompt_messages
     (1000 x 1000 frame, coordinate_mode="normalized1000", max_objects=8), as used by the comparator evals.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CODE = Path("/Users/conny/Desktop/RLVR/tooling-worktree-20261113")
MANIFEST = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/monuseg_official30_grpo_v1/validation.jsonl")
PROCESSOR_CONFIG = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020/h1-9b-d4-sft448/adapter/processor_config.json")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def unpatchify(pixel_values, grid, patch, merge, temporal, mean, std):
    """Inverse of Qwen2VLImageProcessor's view/permute/reshape and normalization; returns HxWx3 float in 0..255."""
    import numpy as np
    t, gh, gw = grid
    channel = 3
    x = np.asarray(pixel_values, dtype=np.float64).reshape(
        1, t, gh // merge, gw // merge, merge, merge, channel, temporal, patch, patch)
    # forward permute was (0,1,4,7,5,8,3,2,6,9) from (b,t,tp,c,gh/m,m,p,gw/m,m,p)
    # so current axes are (b,t,gh/m,gw/m,m_h,m_w,c,tp,p_h,p_w); go back to (b,t,tp,c,gh/m,m_h,p_h,gw/m,m_w,p_w)
    x = x.transpose(0, 1, 7, 6, 2, 4, 8, 3, 5, 9)
    x = x.reshape(1, t, temporal, channel, gh * patch, gw * patch)
    frames = x[0, 0]  # (temporal, c, H, W); a still image is repeated over the temporal axis
    if not np.array_equal(frames[0], frames[-1]):
        raise ValueError("Temporal copies of a still image differ")
    image = frames[0].transpose(1, 2, 0)
    mean = np.asarray(mean).reshape(1, 1, 3)
    std = np.asarray(std).reshape(1, 1, 3)
    return (image * std + mean) * 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transformers-dir", required=True)
    parser.add_argument("--out", default=str(HERE / "inputs"))
    args = parser.parse_args()
    sys.path.insert(0, str(CODE))
    sys.path.append(args.transformers_dir)  # after site-packages: project numpy/torch/torchvision win
    import numpy as np
    import torch
    import torchvision
    import transformers
    from PIL import Image
    from transformers import AutoImageProcessor
    from nucleus_rl.evaluate import read_manifest
    from nucleus_rl.sft_data import sft_prompt_messages

    out = Path(args.out)
    (out / "images448").mkdir(parents=True, exist_ok=True)
    config = json.loads(PROCESSOR_CONFIG.read_text())["image_processor"]
    (out / "processor").mkdir(exist_ok=True)
    (out / "processor" / "preprocessor_config.json").write_text(json.dumps(config, indent=1))
    processor = AutoImageProcessor.from_pretrained(str(out / "processor"))
    rows = read_manifest(MANIFEST)
    if len(rows) != 64 or any(r["split"] != "validation" for r in rows):
        raise ValueError("Expected the 64-crop validation manifest")
    messages = sft_prompt_messages(1000, 1000, coordinate_mode="normalized1000", max_objects=8)
    assert [m["role"] for m in messages] == ["system", "user"]
    records, max_dev = [], 0.0
    for index, row in enumerate(rows):
        raw = Path(row["image_path"]).read_bytes()
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB")
        if image.size != (128, 128):
            raise ValueError(f"{row['id']}: expected a 128 px crop, got {image.size}")
        if row.get("image_sha256") and sha256_bytes(raw) != row["image_sha256"]:
            raise ValueError(f"{row['id']}: image file hash differs from the manifest")
        feats = processor(images=image, return_tensors="pt")
        grid = feats["image_grid_thw"].tolist()[0]
        if grid != [1, 28, 28]:
            raise ValueError(f"{row['id']}: unexpected patch grid {grid}")
        recovered = unpatchify(feats["pixel_values"].numpy(), grid, config["patch_size"], config["merge_size"],
                               config["temporal_patch_size"], config["image_mean"], config["image_std"])
        dev = float(np.abs(recovered - np.round(recovered)).max())
        max_dev = max(max_dev, dev)
        if dev > 1e-3 or recovered.min() < -1e-3 or recovered.max() > 255 + 1e-3:
            raise ValueError(f"{row['id']}: recovered pixels are not uint8 (max deviation {dev})")
        array = np.round(recovered).astype(np.uint8)
        assert array.shape == (448, 448, 3)
        png_path = out / "images448" / f"{index:02d}_{row['id']}.png"
        Image.fromarray(array).save(png_path, format="PNG")
        png = png_path.read_bytes()
        with Image.open(png_path) as source:
            reloaded = np.asarray(source.convert("RGB"))
        if not np.array_equal(reloaded, array):
            raise ValueError(f"{row['id']}: PNG round trip changed pixels")
        again = processor(images=Image.fromarray(reloaded), return_tensors="pt")
        identical = bool(torch.equal(again["pixel_values"], feats["pixel_values"]))
        if not identical or again["image_grid_thw"].tolist()[0] != grid:
            raise ValueError(f"{row['id']}: the 448 PNG does not reproduce the processor input exactly")
        # How far a plain PIL bicubic resize is from what Qwen saw (documentation only).
        pil = np.asarray(image.resize((448, 448), Image.BICUBIC)).astype(int)
        records.append({
            "index": index, "id": row["id"], "patient_id": row["patient_id"],
            "image_path": row["image_path"], "mask_path": row["mask_path"],
            "image_file_sha256": sha256_bytes(raw),
            "png448_path": str(png_path), "png448_sha256": sha256_bytes(png),
            "png448_pixels_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "processor_grid_thw": grid, "processed_width": 448, "processed_height": 448,
            "pixel_values_roundtrip_identical": identical,
            "max_abs_diff_vs_pil_bicubic": int(np.abs(pil - array.astype(int)).max()),
            "mean_abs_diff_vs_pil_bicubic": float(np.abs(pil - array.astype(int)).mean()),
            "system": messages[0]["content"], "user_text": messages[1]["content"],
        })
    with (out / "inputs.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    meta = {"manifest": str(MANIFEST), "manifest_sha256": sha256_bytes(MANIFEST.read_bytes()),
            "processor_config": str(PROCESSOR_CONFIG), "processor_class": type(processor).__name__,
            "processor_backend_mro": [c.__name__ for c in type(processor).__mro__[:3]],
            "transformers": transformers.__version__, "torch": torch.__version__,
            "torchvision": torchvision.__version__, "crops": len(records),
            "max_deviation_from_integer": max_dev,
            "all_pixel_values_roundtrip_identical": all(r["pixel_values_roundtrip_identical"] for r in records),
            "max_abs_diff_vs_pil_bicubic": max(r["max_abs_diff_vs_pil_bicubic"] for r in records),
            "mean_abs_diff_vs_pil_bicubic": float(np.mean([r["mean_abs_diff_vs_pil_bicubic"] for r in records])),
            "system": messages[0]["content"], "user_text": messages[1]["content"]}
    (out / "inputs_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("system", "user_text")}, indent=1))


if __name__ == "__main__":
    main()
