#!/bin/zsh
# Run once ~/.config/anthropic/api_key exists (or ANTHROPIC_API_KEY is exported). Stops on the first failure.
# Every step is resumable: re-running skips calls already in raw/*.jsonl.
set -e
cd /Users/conny/Desktop/RLVR/local-notes/fable-baseline-20261201
PY=/Users/conny/Desktop/RLVR/S-Seg-RLVR-/.venv/bin/python
API=api-venv/bin/python
$API call_fable.py --mode greedy --estimate               # exact input tokens via count_tokens (free)
$API call_fable.py --mode greedy --limit 1                # (d) one crop first
$API show_last.py
rm -rf scores/check1 && $PY score.py greedy raw/greedy.jsonl scores/check1 >/dev/null   # 63 missing crops count as invalid here
head -1 scores/check1/per_crop.jsonl | cut -c1-400   # crop 0: format_valid, pq, tp/fp/fn
echo "Check the answer above, then press Enter to run the remaining 63 greedy calls (Ctrl-C to stop)."; read
$API call_fable.py --mode greedy                          # remaining 63 crops
rm -rf scores/greedy && $PY score.py greedy raw/greedy.jsonl scores/greedy
echo "Greedy scored. Press Enter to run the 1024 sampled calls (Ctrl-C to stop)."; read
$API call_fable.py --mode samples --k 16
rm -rf scores/samples && $PY score.py samples raw/samples.jsonl scores/samples
rm -rf scores/samples_pq && $PY score.py samples-pq raw/samples.jsonl scores/samples_pq   # optional, ~15 min CPU
$PY overlays.py raw/greedy.jsonl overlays/greedy.png
$PY overlays.py raw/samples.jsonl overlays/sample00.png --sample 0
$PY summarize.py
