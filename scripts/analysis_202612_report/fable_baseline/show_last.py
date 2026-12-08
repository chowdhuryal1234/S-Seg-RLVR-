"""Print the last raw response of raw/greedy.jsonl (status, stop reason, usage, answer text)."""
import json
r = [json.loads(line) for line in open("raw/greedy.jsonl")][-1]
print("status", r["status"], "| stop_reason", r.get("stop_reason"), "| usage", r.get("usage"))
print("text:", (r.get("text") or r.get("error") or "")[:800])
