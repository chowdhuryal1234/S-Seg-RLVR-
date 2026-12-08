#!/usr/bin/env python3
"""Unit tests for the demo's geometry and input checks: plain asserts, no pytest, CPU only, a few seconds.

Purpose
  Check, without any model or SAM: (1) tile positions equal prepare_stitch_eval.positions and the grids of the four
  validation images; (2) pixel <-> normalized-1000 conversion round-trips through the project's SFT target writer,
  parser and objects_to_original; (3) stitching of a synthetic image, both with stitch_eval.stitch alone and through
  demo_segment.main end to end (a stub segmenter fills the ellipse inside each box); (4) the voting functions in
  vote_cluster.py are the analysis code (same source text, same clusters on random boxes); (5) refusals: sealed
  test-set paths, non-empty output, bad image modes and sizes, adapter mismatches, incomplete --completions.
CLI
  python -I -B tests/test_demo_geometry.py   (from the repository root)
  Optional: DEMO_STITCH_DIR (data/monuseg_stitch_v1 with whole.jsonl, tiles.jsonl) and DEMO_ANALYSIS_DIR (the
  analysis folder holding voting_threshold.py and sam_check.py); tests needing a missing input are skipped.
Inputs (read-only): the project code in demo_segment.DEFAULT_CODE; data/monuseg_stitch_v1/whole.jsonl and
  tiles.jsonl (grid metadata only, no masks); analysis-threshold/voting_threshold.py and sam_check.py (source text
  and cluster() behaviour).
Outputs: one line per test and a summary; exit status 1 on any failure. Temporary files live in a temporary
  directory inside this folder and are deleted.
Limitations: synthetic discs stand in for nuclei and a stub stands in for SAM, so mask quality is not tested here
  (test_demo_cpu.py runs the real SAM2.1-tiny on validation crops).
"""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace

sys.dont_write_bytecode = True
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts" / "demo"))
import demo_segment as demo  # noqa: E402
import vote_cluster  # noqa: E402

sys.path.insert(0, demo.DEFAULT_CODE)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from nucleus_rl.evaluate import objects_to_original  # noqa: E402
from nucleus_rl.rewards import ObjectPrompt, masks_to_instances, parse_completion  # noqa: E402
from nucleus_rl.sft_data import instance_prompt_objects  # noqa: E402
from scripts.prepare_stitch_eval import positions  # noqa: E402
from scripts.stitch_eval import match, stitch  # noqa: E402

# Optional local inputs (ignored by Git); a test that needs a missing one is skipped, not failed.
STITCH = Path(os.environ.get("DEMO_STITCH_DIR", ROOT / "data" / "monuseg_stitch_v1"))
ANALYSIS = Path(os.environ["DEMO_ANALYSIS_DIR"]) if os.environ.get("DEMO_ANALYSIS_DIR") else None
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def discs(width, height, count, seed, radius=(4, 10), gap=3):
    """Instance map of non-overlapping discs (ids 1..count), placed by seeded rejection sampling."""
    rng = np.random.default_rng(seed)
    labels, placed = np.zeros((height, width), np.int32), []
    yy, xx = np.mgrid[0:height, 0:width] + 0.5
    while len(placed) < count:
        r = rng.uniform(*radius)
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        if all((cx - x) ** 2 + (cy - y) ** 2 > (r + q + gap) ** 2 for x, y, q in placed):
            inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
            if inside.sum() >= 12:
                placed.append((cx, cy, r))
                labels[inside] = len(placed)
    return labels


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def answer(tile_labels, cap=8):
    """The SFT target writer's objects (normalized1000, top-to-bottom), first `cap`, as an answer text."""
    n = int(np.count_nonzero(np.unique(tile_labels)))
    objects = instance_prompt_objects(tile_labels, max_objects=max(n, 1), coordinate_mode="normalized1000")[:cap] \
        if n else []
    return "<answer>" + json.dumps({"objects": objects}, separators=(",", ":")) + "</answer>"


class StubSAM:
    """Stands in for FrozenSAM2: each object's mask is the ellipse inscribed in its box."""
    device = "stub"
    metadata = {"checkpoint_sha256": demo.SAM_SHA256}

    def predict(self, image, objects, image_key=None):
        w, h = image.size
        yy, xx = np.mgrid[0:h, 0:w] + 0.5
        masks = [((xx - (o.box[0] + o.box[2]) / 2) / ((o.box[2] - o.box[0]) / 2)) ** 2
                 + ((yy - (o.box[1] + o.box[3]) / 2) / ((o.box[3] - o.box[1]) / 2)) ** 2 <= 1 for o in objects]
        return masks_to_instances(np.stack(masks) if masks else np.zeros((0, h, w), bool),
                                  scores=np.ones(len(masks)) if masks else None)

    def verify_unchanged(self):
        return {"stub": True}


def adapter(root, name, frame="normalized1000", pixels=200704, base="Qwen/Qwen3.5-9B", init_sha=None, manifest=None):
    path = root / name
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base, "revision": REV, "r": 16}))
    config = {"coordinate_frame": frame, "prompt_style": "schema", "min_pixels": pixels, "max_pixels": pixels}
    (path / "coordinate_config.json").write_text(json.dumps({**config, **(
        {"init_adapter_sha256": init_sha} if init_sha else {})}))
    if manifest:
        (path / "sft_checkpoint.json").write_text(json.dumps({"files": {"adapter_model.safetensors": manifest}}))
    return path


def argv(image, output, init, *extra):
    return ["--image", str(image), "--output", str(output), "--model", "9b", "--revision", REV,
            "--init-adapter", str(init), "--sam-checkpoint", "unused-with-stub", *extra]


class Skip(Exception):
    pass


def test_tile_positions(tmp):
    if not (STITCH / "tiles.jsonl").is_file():
        raise Skip(f"{STITCH} not found (set DEMO_STITCH_DIR)")
    mode, xs, ys, tiles = demo.tile_grid((1000, 1000), "auto", "img")
    assert mode == "tiles" and xs == ys == [0, 96, 192, 288, 384, 480, 576, 672, 768, 864, 872] and len(tiles) == 121
    assert tiles[:2] == [("img_x0_y0", 0, 0), ("img_x96_y0", 96, 0)] and tiles[11] == ("img_x0_y96", 0, 96)
    assert demo.tile_grid((128, 128), "auto", "c") == ("crop", [0], [0], [("c", 0, 0)])
    assert demo.tile_grid((128, 128), "tiles", "c") == ("tiles", [0], [0], [("c_x0_y0", 0, 0)])
    assert demo.tile_grid((200, 130), "auto", "r")[1:3] == ([0, 72], [0, 2])
    for length in [128, 129, 200, 223, 224, 225, 320, 999, 1000, 1500]:
        starts = positions(length, 128, 96)
        assert demo.tile_grid((length, 128), "tiles", "s")[1] == starts
        assert starts[0] == 0 and starts[-1] == length - 128 and starts == sorted(set(starts))
        assert all(b - a == 96 for a, b in zip(starts[:-2], starts[1:-1])) and all(
            0 < b - a <= 96 for a, b in zip(starts, starts[1:]))  # every gap <= stride: full coverage, overlap >= 32
    tiles_by_image = {}
    for row in map(json.loads, (STITCH / "tiles.jsonl").read_text().splitlines()):
        tiles_by_image.setdefault(row["source_image_id"], []).append(row["id"])
    for whole in map(json.loads, (STITCH / "whole.jsonl").read_text().splitlines()):
        mode, xs, ys, tiles = demo.tile_grid((whole["width"], whole["height"]), "auto", whole["id"])
        assert (xs, ys) == (whole["tile_x"], whole["tile_y"]) and whole["stride"] == demo.STRIDE
        assert [t[0] for t in tiles] == tiles_by_image[whole["id"]], whole["id"]  # same ids, same order
    try:
        demo.tile_grid((129, 128), "crop", "x")
        raise AssertionError("crop mode accepted a 129x128 image")
    except ValueError:
        pass
    return "grids equal prepare_stitch_eval and the 4 validation images' tiles.jsonl (ids and order)"


def test_normalized_conversion(tmp):
    corner = objects_to_original((ObjectPrompt(box=(0, 0, 1000, 1000), point=(500, 999.9)),), (1000, 1000),
                                 (128, 128))[0][0]
    assert np.allclose(corner.box, (0, 0, 128, 128), atol=1e-12) and np.allclose(corner.point, (64, 127.98712))
    labels = discs(128, 128, 7, seed=3)
    pixel_targets = instance_prompt_objects(labels, max_objects=8, coordinate_mode="original")
    text = answer(labels)
    parsed = parse_completion(text, width=1000, height=1000, max_objects=8)
    assert parsed.valid and len(parsed.objects) == 7
    back = objects_to_original(parsed.objects, (1000, 1000), (128, 128))[0]
    for obj, target in zip(back, pixel_targets):
        assert np.allclose(obj.box, target["box"], atol=1e-9) and np.allclose(obj.point, target["point"], atol=1e-9)
    prompts, extras, valid = demo.tile_objects([text], (128, 128), None)
    assert valid == [True] and [p.box for p in prompts] == [o.box for o in back] and extras == [{}] * 7
    for bad in ('<answer>{"objects":[{"box":[0,0,1001,10],"point":[1,1]}]}</answer>',  # outside the 0-1000 frame
                '<answer>{"objects":[{"box":[5,5,9,9],"point":[9,9]}]}</answer>',  # point on the open box edge
                "<answer>" + json.dumps({"objects": [{"box": [0, 0, 9, 9], "point": [1, 1]}] * 9}) + "</answer>"):
        assert demo.tile_objects([bad], (128, 128), None) == ([], [], [False])
    return "normalized1000 -> pixels round-trips the SFT targets within 1e-9; invalid answers give no objects"


def test_stitch_synthetic(tmp):
    labels = discs(300, 260, 22, seed=13)  # 22 discs, at most 8 in any tile, 14 seen by more than one tile
    n = int(labels.max())
    mode, xs, ys, tiles = demo.tile_grid((300, 260), "auto", "synthetic")
    rng = np.random.default_rng(0)
    tile_maps = {}
    for _, x, y in tiles:  # oracle tile maps with arbitrary per-tile ids
        piece = labels[y:y + 128, x:x + 128]
        ids = np.unique(piece[piece > 0])
        lut = np.zeros(n + 1, np.int32)
        lut[ids] = rng.permutation(len(ids)) + 1
        tile_maps[(x, y)] = lut[piece]
    canvas = stitch(tile_maps, {"crop": 128, "width": 300, "height": 260, "tile_x": xs, "tile_y": ys})
    counts = match(canvas, labels)
    crossing = sum(len({(x, y) for _, x, y in tiles if (labels[y:y + 128, x:x + 128] == i).any()}) > 1
                   for i in range(1, n + 1))
    assert (counts["tp"], counts["fp"], counts["fn"]) == (n, 0, 0) and abs(counts["iou_sum"] - n) < 1e-9, counts
    assert crossing >= 10, crossing  # the test really exercises nuclei seen by several tiles
    per_tile = max(int(np.count_nonzero(np.unique(m))) for m in tile_maps.values())
    assert per_tile <= 8, per_tile  # so the 8-object cap drops nothing below
    image = tmp / "synthetic.png"
    rgb = np.full((260, 300, 3), 230, np.uint8)
    rgb[labels > 0] = (90, 40, 140)
    Image.fromarray(rgb).save(image)
    completions = tmp / "synthetic.jsonl"
    completions.write_text("".join(json.dumps({"id": t, "text": answer(labels[y:y + 128, x:x + 128])}) + "\n"
                                   for t, x, y in tiles))
    init = adapter(tmp, "sft-a")
    result = demo.main(argv(image, tmp / "out-synthetic", init, "--completions", str(completions)), sam=StubSAM())
    out = tmp / "out-synthetic"
    pred = np.load(out / "instances.npy")
    counts = match(pred, labels)
    assert result["count"] == n and (counts["tp"], counts["fp"], counts["fn"]) == (n, 0, 0), (result["count"], counts)
    assert counts["iou_sum"] / n > 0.85  # inscribed ellipse vs disc
    assert np.array_equal(np.asarray(Image.open(out / "instances.png")), pred) and pred.max() == n
    assert Image.open(out / "overlay.png").size == (300, 260)
    assert len(list((out / "tiles").glob("*.png"))) == len(tiles) == 9
    boxes = [tuple(o["box"]) for o in result["objects"]]
    for i in range(1, n + 1):  # a disc fully inside some tile must appear with its exact bbox in image pixels
        full = [(x, y) for _, x, y in tiles if (labels[y:y + 128, x:x + 128] == i).sum() == (labels == i).sum()]
        if full:
            assert any(np.allclose(b, bbox(labels == i), atol=1e-9) for b in boxes), i
    assert all(o["instance"] in range(1, n + 1) for o in result["objects"])
    crop = tmp / "crop.png"
    Image.fromarray(rgb[:128, :128]).save(crop)
    (tmp / "crop.txt").write_text(answer(labels[:128, :128]))
    result = demo.main(argv(crop, tmp / "out-crop", init, "--completions", str(tmp / "crop.txt")), sam=StubSAM())
    pred = np.load(tmp / "out-crop" / "instances.npy")
    assert result["mode"] == "crop" and result["count"] == len(result["objects"]) == int(np.count_nonzero(
        np.unique(labels[:128, :128])))
    assert [o["instance"] for o in result["objects"]] == list(range(1, result["count"] + 1))  # object order kept
    assert Image.open(tmp / "out-crop" / "overlay.png").size == (512, 512)
    return f"{n} discs ({crossing} seen by >1 tile): oracle stitch exact; demo end to end TP {n}, FP 0, FN 0"


def test_vote_copies(tmp):
    if ANALYSIS is None or not (ANALYSIS / "voting_threshold.py").is_file():
        raise Skip("analysis folder not found (set DEMO_ANALYSIS_DIR)")
    def source(path, name):
        text = Path(path).read_text()
        node = next(n for n in ast.parse(text).body if getattr(n, "name", None) == name)
        return ast.get_source_segment(text, node)
    for name, path in (("iou_matrix", ANALYSIS / "voting_threshold.py"), ("cluster", ANALYSIS / "voting_threshold.py"),
                       ("fused_point", ANALYSIS / "sam_check.py")):
        assert source(path, name) == source(vote_cluster.__file__, name), name
    spec = importlib.util.spec_from_file_location("vt_original", ANALYSIS / "voting_threshold.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    rng = np.random.default_rng(7)
    for trial in range(30):
        centers = rng.uniform(10, 118, (rng.integers(1, 9), 2))
        samples = []
        for _ in range(16):
            keep = centers[rng.random(len(centers)) < 0.7][:8]
            jitter = rng.normal(0, 2, (len(keep), 4))
            samples.append([[c[0] - 6 + j[0], c[1] - 6 + j[1], c[0] + 6 + j[2], c[1] + 6 + j[3]]
                            for c, j in zip(keep, jitter)] if rng.random() > 0.1 else [])
        assert vote_cluster.cluster(samples) == original.cluster(samples), trial
    prompts, extras, valid = demo.tile_objects(
        ['<answer>{"objects":[{"box":[100,100,300,300],"point":[150,150]}]}</answer>'] * 3 + ["garbage"],
        (128, 128), 3)
    assert valid == [True, True, True, False] and extras == [{"votes": 3}]
    assert np.allclose(prompts[0].box, (12.8, 12.8, 38.4, 38.4)) and np.allclose(prompts[0].point, (19.2, 19.2))
    assert demo.tile_objects(['<answer>{"objects":[{"box":[100,100,300,300],"point":[150,150]}]}</answer>'] * 2
                             + ['<answer>{"objects":[]}</answer>'] * 2, (128, 128), 3)[0] == []
    return "vote_cluster source == analysis source; identical clusters on 30 random 16-sample box sets"


def test_refusals(tmp):
    def refused(args, error, sam=None):
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # argparse prints its usage on errors
                demo.main(args, sam=sam)
        except error:
            return True
        raise AssertionError(f"not refused: {args}")
    crop = tmp / "rgba.png"
    Image.fromarray(np.full((128, 128, 4), 200, np.uint8)).save(crop)
    init = adapter(tmp, "sft-b", manifest="ab" * 32)
    (tmp / "empty.txt").write_text('<answer>{"objects":[]}</answer>')
    with contextlib.redirect_stdout(io.StringIO()):
        done = demo.main(argv(crop, tmp / "ok", init, "--completions", str(tmp / "empty.txt")), sam=StubSAM())
    assert done["count"] == 0 and done["image"]["input_mode"] == "RGBA"
    assert done["adapters"]["init"]["adapter_sha256"] == "ab" * 32 and done["adapters"]["init"]["sha256_source"] == \
        "sft_checkpoint.json"
    refused(argv(crop, tmp / "ok", init, "--completions", str(tmp / "empty.txt")), SystemExit)  # non-empty output
    sealed = tmp / "MoNuSegTestData" / "TCGA-XX.png"  # never created: refused by name before any file access
    refused(argv(sealed, tmp / "sealed-out", init, "--completions", str(tmp / "empty.txt")), SystemExit)
    assert not sealed.parent.exists() and not (tmp / "sealed-out").exists()
    gray, small = tmp / "gray.png", tmp / "small.png"
    Image.fromarray(np.zeros((128, 128), np.uint8)).save(gray)
    Image.fromarray(np.zeros((100, 300, 3), np.uint8)).save(small)
    refused(argv(gray, tmp / "o1", init, "--completions", str(tmp / "empty.txt")), ValueError)
    refused(argv(small, tmp / "o2", init, "--completions", str(tmp / "empty.txt")), ValueError)
    big = tmp / "big.png"
    Image.fromarray(np.zeros((128, 300, 3), np.uint8)).save(big)
    (tmp / "partial.jsonl").write_text(json.dumps({"id": "big_x0_y0", "text": "x"}) + "\n")
    refused(argv(big, tmp / "o3", init, "--completions", str(tmp / "partial.jsonl")), ValueError)
    refused(argv(crop, tmp / "o4", init, "--completions", str(tmp / "empty.txt"), "--samples", "4"), SystemExit)
    refused(argv(crop, tmp / "o5", init, "--completions", str(tmp / "empty.txt"), "--samples", "4", "--vote-bar",
                 "5"), SystemExit)
    for args, why in (
            (SimpleNamespace(model="9b", revision=REV, init_adapter=adapter(tmp, "proc", frame="processed"),
                             eval_adapter=None), "processed frame"),
            (SimpleNamespace(model="27b", revision=REV, init_adapter=init, eval_adapter=None), "base model"),
            (SimpleNamespace(model="9b", revision="0" * 40, init_adapter=init, eval_adapter=None), "revision"),
            (SimpleNamespace(model="9b", revision=REV, init_adapter=init,
                             eval_adapter=adapter(tmp, "grpo-px", pixels=50176, init_sha="ab" * 32)), "max_pixels"),
            (SimpleNamespace(model="9b", revision=REV, init_adapter=init,
                             eval_adapter=adapter(tmp, "grpo-sha", init_sha="cd" * 32)), "init sha256")):
        try:
            demo.adapter_contract(args, need_weights=False)
            raise AssertionError(f"adapter mismatch accepted: {why}")
        except ValueError:
            pass
    good = demo.adapter_contract(SimpleNamespace(model="9b", revision=REV, init_adapter=init, eval_adapter=adapter(
        tmp, "grpo-ok", init_sha="ab" * 32)), need_weights=False)
    assert good["eval"]["init_sha256_check"] == "matches --init-adapter" and good["max_pixels"] == 200704
    for name in ("o1", "o2", "o3", "o4", "o5"):
        assert not (tmp / name).exists(), name  # refused before anything was written
    return "sealed path, non-empty output, gray/small images, missing tiles, bad votes, 5 adapter mismatches refused"


def main():
    tests = [test_tile_positions, test_normalized_conversion, test_stitch_synthetic, test_vote_copies, test_refusals]
    failed = skipped = 0
    with tempfile.TemporaryDirectory(prefix="demo-geometry-") as tmp:
        for test in tests:
            folder = Path(tmp) / test.__name__
            folder.mkdir()
            try:
                print(f"PASS {test.__name__}: {test(folder)}")
            except Skip as why:
                skipped += 1
                print(f"SKIP {test.__name__}: {why}")
            except Exception:
                failed += 1
                print(f"FAIL {test.__name__}\n{traceback.format_exc()}")
    print(f"{len(tests) - failed - skipped}/{len(tests)} tests passed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
