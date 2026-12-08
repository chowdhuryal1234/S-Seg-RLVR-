# Analysis, baseline and figure scripts for the final report (Dec 2026)

These scripts produce the numbers and figures in the HDSC 325 final talk (Dec 3) and report (Dec 8).
They read finished run outputs (validation crops only: 64 crops, 384 nuclei) and write tables, JSON and PNGs.
They do not train models and never touch the official MoNuSeg test set.

They were written against a local folder layout, so input and output paths at the top of each script point to
local run directories. Set those paths before running them elsewhere.

| Folder | What it does | Report section |
|---|---|---|
| `fable_baseline/` | Zero-shot Claude Fable 5.2 baseline: build inputs, call the API (key read from `ANTHROPIC_API_KEY` or `~/.config/anthropic/api_key`), parse, score with the same SAM 2.1 pipeline, summarize | 4.6, 5.1 |
| `analysis_q/` | Q1 input size, Q2a coverage over 16 samples, Q2b dropped boxes, Q3a per-nucleus support, Q5 never-found nuclei, Q6 pooled RQ/SQ | 5.5, 5.6, 6.3, 6.4 |
| `miss_anatomy/` | PQ decomposition (share of the gap to the ceiling due to RQ vs SQ), miss anatomy, answer order and stopping | 5.6, 6.4 |
| `prereg/` | Small checks: break-even law per crop, count slope, paired rollouts, resampling null | 6.2 |
| `threshold/` | Voting-threshold and SAM checks (precision-recall of sample voting) | appendix |
| `evidence_ledger/` | One-off tables used to cross-check numbers (greedy table, counts, waterfalls) | checks |
| `ledger/` | Builds the number ledger: every report number recomputed from run files, with paired crop bootstrap (2,000 draws) | all |
| `talk_figures/` | Charts and example overlays for the talk | talk |
| `report_figures/` | Print versions of the same figures for the report (white background, final labels) and the numbered figure set | report figures |

Run the figure scripts with the project environment, for example:

```bash
python scripts/analysis_202612_report/talk_figures/make_charts.py
```
