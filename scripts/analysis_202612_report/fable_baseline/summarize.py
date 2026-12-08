"""Collect comparator numbers from local run files and Fable's scores into summary.json and table.md.

    $PY summarize.py

Greedy rows: every number is recomputed from the run's own after|before|evaluations/step-N completions.jsonl
(TP/FP/FN, invalid, count MAE) and summary.json (mean PQ, mean precision/recall), after checking the run's
arguments.json (448 px: min_pixels = max_pixels = 200704, normalized1000, max_objects 8).
Coverage rows: recomputed with score.support_levels (q3a_support.py definitions) from each support_eval
output's tiles.jsonl, after checking its arguments.json (k 16, T 1, 512 new tokens, 448 px, normalized1000, cap 8).
"""
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402

RUNS = score.RUNS
Q2A = score.Q2A


def check_448(args):
    assert args["min_pixels"] == args["max_pixels"] == 200704, args
    assert args["coordinate_frame"] == "normalized1000" and args["max_objects"] == 8, args


def greedy_row(label, run, part):
    args = json.loads((RUNS / run / "arguments.json").read_text())
    check_448(args)
    folder = RUNS / run / part
    recs = [json.loads(line) for line in open(folder / "completions.jsonl")]
    assert [r["id"] for r in recs] == [r["id"] for r in score.prepared_rows()]
    s = json.loads((folder / "summary.json").read_text())
    t = score.totals(recs)
    return {"label": label, "source": str(folder), "model": args["model"],
            "eval_max_new_tokens": args.get("max_completion_length"),
            "mean_pq": s["mean_pq"], "tp": t["tp"], "fp": t["fp"], "fn": t["fn"],
            "mean_precision": s["mean_precision"], "mean_recall": s["mean_recall"],
            "pooled_precision": t["pooled_precision"], "pooled_recall": t["pooled_recall"],
            "count_mae": t["count_mae"], "invalid": t["invalid"], "crops": t["crops"]}


def coverage_row(label, arm):
    folder = Q2A / arm
    args = json.loads((folder / "arguments.json").read_text())
    check_448(args)
    assert args["samples"] == 16 and args["temperature"] == 1.0 and args["max_new_tokens"] == 512, args
    tiles = [json.loads(line) for line in open(folder / "tiles.jsonl")]
    assert [t["id"] for t in tiles] == [r["id"] for r in score.prepared_rows()]
    lv = score.support_levels(tiles)
    return {"label": label, "source": str(folder), "model": args["model"],
            **{k: lv[k] for k in ("per_sample_recall", "union_recall", "union_no_sliver", "never_hit",
                                  "boxes_per_sample", "invalid_samples", "per_valid_sample_recall")}}


def best_9b_grpo():
    """Highest greedy PQ among 9B 448 px GRPO arms in runs/grpo_20261020 (selected on these same 64 crops)."""
    best = None
    for run in sorted(RUNS.iterdir()):
        a = run / "arguments.json"
        if not (a.exists() and (run / "after" / "summary.json").exists()):
            continue
        args = json.loads(a.read_text())
        if (args.get("model") != "Qwen/Qwen3.5-9B" or args.get("objective") != "grpo"
                or args.get("max_pixels") != 200704 or args.get("min_pixels") != 200704 or run.name.startswith("canary")):
            continue
        pq = json.loads((run / "after" / "summary.json").read_text())["mean_pq"]
        if json.loads((run / "after" / "summary.json").read_text())["completions"] != 64:
            continue
        if best is None or pq > best[1]:
            best = (run.name, pq)
    return best


def main():
    best9 = best_9b_grpo()
    greedy = [
        greedy_row("Qwen3.5-9B base, no adapter", "h1-9b-d4-sft448", "before"),
        greedy_row("9B SFT H1@128 (GRPO start)", "h1-9b-d4-sft448", "evaluations/step-128"),
        greedy_row("9B SFT H1 final (512 steps)", "h1-9b-d4-sft448", "after"),
        greedy_row("9B continued SFT C2x", "c2x-9b448c128-sftcont", "after"),
        greedy_row("9B GRPO-PQ G6x", "g6x-9b448c128-pq", "after"),
        greedy_row("9B GRPO-PQ+count G8x", "g8x-9b448c128-pqcount", "after"),
        greedy_row(f"9B best greedy GRPO ({best9[0]})", best9[0], "after"),
        greedy_row("Qwen3.6-27B base, no adapter", "h2-27b-d4-sft448", "before"),
        greedy_row("27B SFT H2@128 (GRPO start)", "h2-27b-d4-sft448", "evaluations/step-128"),
        greedy_row("27B SFT H2 final (512 steps)", "h2-27b-d4-sft448", "after"),
        greedy_row("27B GRPO-PQ G7 (best 27B)", "g7-27b448c128-pq", "after"),
        greedy_row("27B GRPO-PQ+count G9", "g9-27b448c128-pqcount-try3", "after"),
    ]
    oracle = json.loads((RUNS / "diag-oracle/oracle.json").read_text())["tiny"]
    oracle_row = {"label": "Oracle: GT box+point prompts -> SAM2.1-tiny", "source": str(RUNS / "diag-oracle/oracle.json"),
                  "mean_pq": oracle["macro_pq"], "tp": oracle["tp"], "fp": sum(r["fp"] for r in oracle["records"]),
                  "fn": sum(r["fn"] for r in oracle["records"]), "count_mae": oracle["count_mae"], "invalid": 0,
                  "mean_precision": statistics.mean(r["precision"] for r in oracle["records"]),
                  "mean_recall": statistics.mean(r["recall"] for r in oracle["records"])}
    coverage = [
        coverage_row("9B SFT H1@128 (GRPO start)", "s9-h1c128"),
        coverage_row("9B SFT H1 final (ckpt 512)", "s9-h1c512"),
        coverage_row("9B continued SFT C2x", "c2x"),
        coverage_row("9B GRPO-PQ G6x", "g6x"),
        coverage_row("9B GRPO-PQ+count G8x", "g8x"),
        coverage_row("9B GRPO-obj lambda 0.25", "q3a-obj025"),
        coverage_row("27B SFT H2@128 (GRPO start)", "s27-h2c128"),
        coverage_row("27B GRPO-PQ G7", "g7"),
        coverage_row("27B GRPO-PQ+count G9", "n2-g9"),
    ]
    fable = {}
    for name in ("greedy", "samples"):
        path = HERE / "scores" / name / "summary.json"
        fable[name] = json.loads(path.read_text()) if path.exists() else None
    out = {"greedy_comparators": greedy, "oracle": oracle_row, "coverage_comparators": coverage, "fable": fable,
           "sanity": json.loads((HERE / "sanity/sanity.json").read_text()) if (HERE / "sanity/sanity.json").exists() else None}
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))

    lines = ["| Policy (64 crops, 448 px) | PQ | TP / FP / FN | precision | recall | count MAE | invalid |",
             "|---|---|---|---|---|---|---|"]
    fg = fable["greedy"]
    if fg:
        lines.append(f"| **Claude Fable 5.2** (no adapter; 1 default-sampled call, effort low) | **{fg['mean_pq']:.3f}** | "
                     f"{fg['tp']} / {fg['fp']} / {fg['fn']} | {fg['mean_precision']:.3f} | {fg['mean_recall']:.3f} | "
                     f"{fg['count_mae']:.2f} | {fg['invalid']} |")
    else:
        lines.append("| **Claude Fable 5.2** | pending (no API key yet) | | | | | |")
    for r in greedy + [oracle_row]:
        lines.append(f"| {r['label']} | {r['mean_pq']:.3f} | {r['tp']} / {r['fp']} / {r['fn']} | {r['mean_precision']:.3f} | "
                     f"{r['mean_recall']:.3f} | {r['count_mae']:.2f} | {r['invalid']} |")
    lines += ["", "| Policy (k = 16, T = 1) | per-sample recall | union@16 | union@16 no slivers | never hit | boxes/sample | invalid samples |",
              "|---|---|---|---|---|---|---|"]
    fs = fable["samples"]
    if fs:
        lines.append(f"| **Claude Fable 5.2** (16 default-sampled calls; T not settable) | **{fs['per_sample_recall']:.3f}** | "
                     f"**{fs['union_recall']:.3f}** | {fs['union_no_sliver']:.3f} | {fs['never_hit']:.3f} | "
                     f"{fs['boxes_per_sample']:.2f} | {fs['invalid_samples']}/1024 |")
    else:
        lines.append("| **Claude Fable 5.2** | pending (no API key yet) | | | | | |")
    for r in coverage:
        lines.append(f"| {r['label']} | {r['per_sample_recall']:.3f} | {r['union_recall']:.3f} | {r['union_no_sliver']:.3f} | "
                     f"{r['never_hit']:.3f} | {r['boxes_per_sample']:.2f} | {r['invalid_samples']}/1024 |")
    (HERE / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nsources:")
    for r in greedy + [oracle_row] + coverage:
        print(f"  {r['label']}: {r['source']}")


if __name__ == "__main__":
    main()
