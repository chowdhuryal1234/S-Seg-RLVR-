"""Score Fable's raw answers with the project's own scoring code (project venv; no API access needed).

    PY=/Users/conny/Desktop/RLVR/S-Seg-RLVR-/.venv/bin/python
    $PY score.py sanity                                  # reproduce logged comparator numbers (step 6)
    $PY score.py oracle-targets                          # GT-derived answers, used only by the dry-run mock
    $PY score.py greedy  raw/greedy.jsonl  scores/greedy     # PQ etc. via ArtifactScorer + frozen SAM2.1-tiny
    $PY score.py samples raw/samples.jsonl scores/samples    # union@16 etc. via support_eval.match (no SAM)
    $PY score.py samples-pq raw/samples.jsonl scores/samples_pq  # optional: SAM PQ of each of the 16 draws

Greedy path = the comparator evals' path with the Qwen generate() call replaced by the saved text:
nucleus_rl.evaluate.ArtifactScorer.score(text, row) parses with nucleus_rl.rewards.parse_completion (1000 x 1000
frame, max_objects 8; invalid -> empty prediction, never repaired), converts with objects_to_original, runs
nucleus_rl.segmenter.FrozenSAM2 (sam2.1_hiera_tiny.pt, configs/sam2.1/sam2.1_hiera_t.yaml, CPU as in the
comparator runs) and nucleus_rl.rewards.evaluate_prediction. Rows carry the same geometry fields
prepare_coordinate_rows gives them (normalized1000, original 128, processed 448).

Samples path = scripts/support_eval.py with the generate() call replaced by saved texts: gt_instances, match
(box IoU > 0.5, greedy one-to-one), tile_support, aggregate; boxes/sample and union-without-slivers as in
paper-1119/analysis/q3a_support.py. A sample with no usable answer (refusal, truncation, API error) is an
invalid sample with zero hits, as support_eval treats an unparsable completion.
"""
import json
from pathlib import Path
import statistics
import sys

CODE = Path("/Users/conny/Desktop/RLVR/tooling-worktree-20261113")
SUPPORT = Path("/Users/conny/Desktop/RLVR/support-worktree-20261119/scripts")
sys.path.insert(0, str(CODE))
import nucleus_rl  # noqa: E402,F401 - pin the tooling worktree's package before support_eval edits sys.path
from nucleus_rl.evaluate import ArtifactScorer, read_manifest, objects_to_original, write_json  # noqa: E402
from nucleus_rl.rewards import parse_completion  # noqa: E402

sys.path.insert(1, str(SUPPORT))
import support_eval  # noqa: E402

HERE = Path(__file__).resolve().parent
RLVR = Path("/Users/conny/Desktop/RLVR")
MANIFEST = RLVR / "S-Seg-RLVR-/data/monuseg_official30_grpo_v1/validation.jsonl"
SAM_CHECKPOINT = RLVR / "S-Seg-RLVR-/checkpoints/sam2.1_hiera_tiny.pt"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
RUNS = RLVR / "S-Seg-RLVR-/runs/grpo_20261020"
Q2A = RLVR / "local-notes/paper-1119/analysis/q2a-results"
MAX_OBJECTS = 8
FRAME = (1000, 1000)


def prepared_rows():
    """Manifest rows with the geometry fields prepare_coordinate_rows records for normalized1000 at 448 px."""
    rows = read_manifest(MANIFEST)
    return [{**row, "coordinate_frame": "normalized1000", "original_width": 128, "original_height": 128,
             "processed_width": 448, "processed_height": 448, "prompt_width": 1000, "prompt_height": 1000}
            for row in rows]


def load_raw(path, mode):
    """Last record per (id, sample); a successful record wins over an error for the same pair."""
    best = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["id"], r["sample"])
        if key not in best or r.get("status") == "ok" or best[key].get("status") != "ok":
            best[key] = r
    return best


def text_of(record):
    if record is None or record.get("status") != "ok":
        return ""  # missing or errored call: scored as an invalid (empty) answer
    return record.get("text") or ""


def response_flags(record):
    if record is None:
        return {"api_status": "missing", "stop_reason": None}
    return {"api_status": record.get("status"), "stop_reason": record.get("stop_reason"),
            "output_tokens": (record.get("usage") or {}).get("output_tokens"),
            "input_tokens": (record.get("usage") or {}).get("input_tokens")}


def score_greedy(texts, out_dir, segmenter=None, flags=None):
    """texts: list of 64 strings in manifest order. Returns (records, summary)."""
    from nucleus_rl.segmenter import FrozenSAM2
    rows = prepared_rows()
    assert len(texts) == len(rows)
    segmenter = segmenter or FrozenSAM2(str(SAM_CHECKPOINT), SAM_CONFIG, device="cpu")
    scorer = ArtifactScorer(segmenter, out_dir, MAX_OBJECTS)
    records = []
    for i, (row, text) in enumerate(zip(rows, texts)):
        record = scorer.score(text, row)
        scorer.record_group([record])
        records.append({**record, **((flags or [{}] * len(rows))[i])})
    summary = scorer.summary()
    summary.update(totals(records))
    summary["sam"] = segmenter.verify_unchanged()
    return records, summary, segmenter


def totals(records):
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    return {"crops": len(records), "tp": tp, "fp": fp, "fn": fn, "gt": sum(r["gt_count"] for r in records),
            "pred": sum(r["pred_count"] for r in records),
            "pooled_precision": tp / (tp + fp) if tp + fp else None, "pooled_recall": tp / (tp + fn),
            "count_mae": statistics.mean(abs(r["pred_count"] - r["gt_count"]) for r in records),
            "invalid": sum(not r["format_valid"] for r in records)}


def support_tiles(text_lists):
    """text_lists: per crop (manifest order), the list of k texts. Returns tile records like support_eval."""
    import numpy as np
    from PIL import Image
    rows = prepared_rows()
    tiles = []
    for row, texts in zip(rows, text_lists):
        with Image.open(row["mask_path"]) as source:
            gt = support_eval.gt_instances(np.asarray(source), row.get("edge_sliver_instance_ids"),
                                           row.get("truncated_instance_ids"))
        hits, objects, invalid = [], [], 0
        for text in texts:
            parsed = parse_completion(text, width=FRAME[0], height=FRAME[1], max_objects=MAX_OBJECTS)
            if not parsed.valid:
                invalid += 1
                hits.append(set())
                objects.append(0)
                continue
            converted, _ = objects_to_original(parsed.objects, FRAME, (128, 128))
            hits.append(support_eval.match([list(o.box) for o in converted], [g["box"] for g in gt], 0.5))
            objects.append(len(converted))
        tiles.append({"id": row["id"], "dataset": row.get("dataset", "monuseg"),
                      **support_eval.tile_support(gt, hits), "invalid": invalid, "objects": objects,
                      "gids": [g["gid"] for g in gt], "slivers": [g["gid"] for g in gt if g["sliver"]]})
    return tiles


def support_levels(tiles):
    """The q3a_support.py metric definitions, on all crops."""
    import numpy as np
    k = {t["samples"] for t in tiles}
    assert len(k) == 1, k
    k = k.pop()
    gt = gtn = hits = union = union_ns = boxes = valid_weighted = 0
    for t in tiles:
        c = np.array(t["hit_counts"])
        ns = np.array([g not in t["slivers"] for g in t["gids"]])
        gt += len(c)
        gtn += int(ns.sum())
        hits += int(c.sum())
        union += int((c > 0).sum())
        union_ns += int(((c > 0) & ns).sum())
        boxes += sum(t["objects"])
        valid_weighted += len(c) * (t["samples"] - t["invalid"])
    return {"k": k, "crops": len(tiles), "gt": gt, "per_sample_recall": hits / (gt * k), "union_recall": union / gt,
            "union_no_sliver": union_ns / gtn, "never_hit": 1 - union / gt, "boxes_per_sample": boxes / (len(tiles) * k),
            "per_valid_sample_recall": hits / valid_weighted if valid_weighted else None,
            "invalid_samples": sum(t["invalid"] for t in tiles),
            "support_eval_aggregate": support_eval.aggregate(tiles)["ALL"]}


def cmd_greedy(raw_path, out_dir):
    raw = load_raw(raw_path, "greedy")
    rows = prepared_rows()
    picked = [raw.get((row["id"], 0)) for row in rows]
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; scoring never overwrites artifacts")
    records, summary, _ = score_greedy([text_of(r) for r in picked], out_dir / "artifacts",
                                       flags=[response_flags(r) for r in picked])
    summary["api"] = api_summary(picked)
    with (out_dir / "per_crop.jsonl").open("w") as stream:
        for r in records:
            stream.write(json.dumps({k: r[k] for k in (
                "id", "patient_id", "format_valid", "parse_error", "pq", "dq", "sq", "precision", "recall", "tp",
                "fp", "fn", "pred_count", "gt_count", "count_error", "api_status", "stop_reason", "output_tokens",
                "input_tokens", "text", "overlay_path") if k in r}) + "\n")
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("mean_pq", "tp", "fp", "fn", "mean_precision", "mean_recall",
                                             "pooled_precision", "pooled_recall", "mean_count_error", "invalid",
                                             "api")}, indent=1))


def api_summary(records):
    ok = [r for r in records if r and r.get("status") == "ok"]
    return {"calls_expected": len(records), "missing": sum(r is None for r in records),
            "errors": sum(1 for r in records if r and r.get("status") != "ok"),
            "refusals": sum(r.get("stop_reason") == "refusal" for r in ok),
            "max_tokens_truncations": sum(r.get("stop_reason") == "max_tokens" for r in ok),
            "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in ok),
            "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in ok),
            "output_tokens_max": max([(r.get("usage") or {}).get("output_tokens", 0) for r in ok], default=None)}


def cmd_samples(raw_path, out_dir, k=16):
    raw = load_raw(raw_path, "samples")
    rows = prepared_rows()
    picked = [[raw.get((row["id"], s)) for s in range(k)] for row in rows]
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; scoring never overwrites artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = support_tiles([[text_of(r) for r in row] for row in picked])
    with (out_dir / "tiles.jsonl").open("w") as stream:
        for t in tiles:
            stream.write(json.dumps(t) + "\n")
    levels = support_levels(tiles)
    levels["api"] = api_summary([r for row in picked for r in row])
    write_json(out_dir / "summary.json", levels)
    print(json.dumps({k: v for k, v in levels.items() if k != "support_eval_aggregate"}, indent=1))


def cmd_samples_pq(raw_path, out_dir, k=16):
    """Optional: SAM-score each of the k sampled answer sets like a greedy eval, to show the spread of a
    single-call PQ (Fable has no greedy decoding). Writes per-sample summaries; never used for coverage."""
    raw = load_raw(raw_path, "samples")
    rows = prepared_rows()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; scoring never overwrites artifacts")
    segmenter, per_sample = None, []
    for s in range(k):
        picked = [raw.get((row["id"], s)) for row in rows]
        _, summary, segmenter = score_greedy([text_of(r) for r in picked], out_dir / f"sample{s:02d}", segmenter,
                                             flags=[response_flags(r) for r in picked])
        per_sample.append({"sample": s, **{key: summary[key] for key in ("mean_pq", "tp", "fp", "fn", "mean_precision",
                                                                       "mean_recall", "count_mae", "invalid")}})
        print(per_sample[-1], flush=True)
    pqs = [p["mean_pq"] for p in per_sample]
    result = {"samples": per_sample, "mean_pq_mean": statistics.mean(pqs), "mean_pq_sd": statistics.stdev(pqs),
              "mean_pq_min": min(pqs), "mean_pq_max": max(pqs)}
    write_json(out_dir / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=1))


def cmd_sanity():
    """Step 6: reproduce a logged Qwen greedy eval and recount one q2a arm, through this script's code paths."""
    rows = prepared_rows()
    ids = [r["id"] for r in rows]
    report = {"manifest": str(MANIFEST)}
    # (0) same crops, same order as the comparators
    for name, path in {"h1_after": RUNS / "h1-9b-d4-sft448/after/completions.jsonl",
                       "h2_before": RUNS / "h2-27b-d4-sft448/before/completions.jsonl",
                       "g7_after": RUNS / "g7-27b448c128-pq/after/completions.jsonl",
                       "q2a_s9-h1c128": Q2A / "s9-h1c128/tiles.jsonl"}.items():
        other = [json.loads(line)["id"] for line in open(path)]
        report[f"order_matches_{name}"] = other == ids
    # (1) greedy: H1 (9B SFT, 448 px) final evaluation, its saved texts re-scored here
    logged = [json.loads(line) for line in open(RUNS / "h1-9b-d4-sft448/after/completions.jsonl")]
    logged_summary = json.loads((RUNS / "h1-9b-d4-sft448/after/summary.json").read_text())
    scratch = HERE / "sanity" / "h1_after_rescored"
    if scratch.exists() and any(scratch.iterdir()):
        raise SystemExit(f"{scratch} exists; delete it to re-run the sanity check")
    records, summary, _ = score_greedy([r["text"] for r in logged], scratch)
    per_crop = [{"id": a["id"], "logged": [a["tp"], a["fp"], a["fn"], round(a["pq"], 6)],
                 "rescored": [b["tp"], b["fp"], b["fn"], round(b["pq"], 6)]} for a, b in zip(logged, records)]
    mismatches = [p for p in per_crop if p["logged"][:3] != p["rescored"][:3] or abs(p["logged"][3] - p["rescored"][3]) > 1e-3]
    report["greedy_h1_after"] = {
        "logged": {"mean_pq": logged_summary["mean_pq"], **{k: v for k, v in totals(logged).items() if k in ("tp", "fp", "fn", "invalid", "count_mae")},
                   "mean_precision": logged_summary["mean_precision"], "mean_recall": logged_summary["mean_recall"]},
        "rescored": {"mean_pq": summary["mean_pq"], **{k: summary[k] for k in ("tp", "fp", "fn", "invalid", "count_mae")},
                     "mean_precision": summary["mean_precision"], "mean_recall": summary["mean_recall"]},
        "crops_with_tp_fp_fn_or_pq_mismatch": mismatches,
        "max_abs_pq_diff": max(abs(p["logged"][3] - p["rescored"][3]) for p in per_crop)}
    # (2) samples: recount the 9B start's k=16 sampled answers (support_eval output) from its samples.jsonl
    samples = {json.loads(line)["id"]: json.loads(line)["texts"] for line in open(Q2A / "s9-h1c128/samples.jsonl")}
    logged_tiles = {json.loads(line)["id"]: json.loads(line) for line in open(Q2A / "s9-h1c128/tiles.jsonl")}
    tiles = support_tiles([samples[i] for i in ids])
    tile_mismatch = [t["id"] for t in tiles if (t["hit_counts"], t["invalid"], t["objects"], t["gids"], t["slivers"]) !=
                     tuple(logged_tiles[t["id"]][f] for f in ("hit_counts", "invalid", "objects", "gids", "slivers"))]
    levels = support_levels(tiles)
    q3a = json.loads((RLVR / "local-notes/paper-1119/analysis/q3a-support.json").read_text())["levels"]["s9-h1c128"]
    report["samples_s9_h1c128"] = {
        "tiles_with_hit_count_mismatch": tile_mismatch,
        "recounted": {k: levels[k] for k in ("per_sample_recall", "union_recall", "union_no_sliver", "never_hit",
                                            "boxes_per_sample", "invalid_samples")},
        "q3a_support_json": {k: q3a[k] for k in ("per_sample_recall", "union_recall", "union_no_sliver", "never_hit",
                                                "boxes_per_sample", "invalid_samples")}}
    write_json(HERE / "sanity" / "sanity.json", report)
    print(json.dumps(report, indent=1))


def cmd_oracle_targets():
    """GT-derived answers in the normalized frame; only for the offline dry run (never sent to the API)."""
    import numpy as np
    from PIL import Image
    from nucleus_rl.sft_data import target_completion
    out = HERE / "inputs" / "oracle_targets.jsonl"
    with out.open("w") as stream:
        for row in prepared_rows():
            with Image.open(row["mask_path"]) as source:
                mask = np.asarray(source)
            stream.write(json.dumps({"id": row["id"], "completion": target_completion(
                mask, max_objects=MAX_OBJECTS, coordinate_mode="normalized1000")}) + "\n")
    print(out)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "sanity":
        cmd_sanity()
    elif command == "oracle-targets":
        cmd_oracle_targets()
    elif command == "greedy":
        cmd_greedy(sys.argv[2], sys.argv[3])
    elif command == "samples":
        cmd_samples(sys.argv[2], sys.argv[3])
    elif command == "samples-pq":
        cmd_samples_pq(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
