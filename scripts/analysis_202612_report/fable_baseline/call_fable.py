"""Query Claude Fable 5.2 on the 64 validation crops with the exact Qwen prompt and 448 px image.

Runs in its own venv (api-venv: anthropic + pillow), never the project venv:

    api-venv/bin/python call_fable.py --mode greedy  --limit 1      # one crop first
    api-venv/bin/python call_fable.py --mode greedy                  # 64 calls
    api-venv/bin/python call_fable.py --mode samples --k 16          # 64 x 16 calls
    api-venv/bin/python call_fable.py --mode greedy --dry-run        # mocked responses, no network, no key

Request (identical for every call): model claude-fable-5-2, max_tokens 512, system = the system message of
nucleus_rl.sft_data.sft_prompt_messages, one user turn = [448x448 PNG image block, user text] (the order of
our chat template), output_config.effort = "low", no `thinking` field (Fable 5.2 always thinks; disabling is
a 400), no temperature (rejected by the model and absent from the SDK), no fallbacks (a refusal is kept and
scored as an invalid answer, never re-run on another model).

Every raw response is appended to raw/<mode>.jsonl (dry runs: dryrun/<mode>.jsonl), including refusals,
max_tokens truncations and API errors. The run is resumable: a (crop id, sample) pair that already has a
response (status "ok") is skipped; pairs whose last attempt errored are retried.

The API key is read from the ANTHROPIC_API_KEY environment variable or the file ~/.config/anthropic/api_key,
nowhere else, and is never printed.
"""
import argparse
import base64
import concurrent.futures as futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time

HERE = Path(__file__).resolve().parent
MODEL = "claude-fable-5-2"
MAX_TOKENS = 512
EFFORT = "low"
PRICE_IN, PRICE_OUT = 8.00 / 1e6, 40.00 / 1e6  # USD per token, claude-fable-5-2 standard tier
KEY_FILE = Path.home() / ".config" / "anthropic" / "api_key"


def load_key():
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text().strip()
    return key or None


def load_inputs():
    rows = [json.loads(line) for line in open(HERE / "inputs" / "inputs.jsonl")]
    assert len(rows) == 64 and [r["index"] for r in rows] == list(range(64))
    assert len({r["system"] for r in rows}) == 1 and len({r["user_text"] for r in rows}) == 1
    for row in rows:
        png = Path(row["png448_path"]).read_bytes()
        if hashlib.sha256(png).hexdigest() != row["png448_sha256"]:
            raise ValueError(f"{row['id']}: 448 px PNG changed since prepare_inputs.py")
        row["png_b64"] = base64.standard_b64encode(png).decode("ascii")
    return rows


def request_params(row):
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": row["system"],
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": row["png_b64"]}},
            {"type": "text", "text": row["user_text"]},
        ]}],
        "output_config": {"effort": EFFORT},
    }


def logged_request(params, row):
    """The request as sent, with the image bytes replaced by their hash."""
    copy = json.loads(json.dumps(params))
    copy["messages"][0]["content"][0]["source"]["data"] = f"<png sha256 {row['png448_sha256']}>"
    return copy


def answer_text(message):
    """Concatenated text blocks only (thinking blocks are not part of the answer), as Qwen's decoded output."""
    return "".join(block.get("text", "") for block in message.get("content", []) if block.get("type") == "text")


class MockClient:
    """Offline stand-in for anthropic.Anthropic covering every response class the real run can produce."""

    def __init__(self):
        self.targets = {}
        path = HERE / "inputs" / "oracle_targets.jsonl"
        if path.exists():
            self.targets = {r["id"]: r["completion"] for r in map(json.loads, open(path))}
        self.messages = self
        self.calls = 0

    def create(self, **params):
        import anthropic
        self.calls += 1
        params = dict(params)
        user_text = params["messages"][0]["content"][1]["text"]
        kind = params.pop("_mock_kind")
        crop_id = params.pop("_mock_id")
        if kind == "error":
            raise RuntimeError("mock transport error")  # not retryable: recorded as status "error"
        content, stop = [{"type": "thinking", "thinking": "", "signature": "mock"}], "end_turn"
        if kind == "oracle":
            content.append({"type": "text", "text": self.targets[crop_id]})
        elif kind == "prose":
            content.append({"type": "text", "text": "Here are the nuclei: " + self.targets[crop_id]})
        elif kind == "truncated":
            content.append({"type": "text", "text": self.targets[crop_id][:40]})
            stop = "max_tokens"
        elif kind == "refusal":
            content, stop = [], "refusal"
        elif kind == "empty_objects":
            content.append({"type": "text", "text": '<answer>{"objects":[]}</answer>'})
        assert user_text and crop_id
        message = {"id": f"msg_mock_{self.calls:05d}", "type": "message", "role": "assistant", "model": MODEL,
                   "content": content, "stop_reason": stop, "stop_sequence": None,
                   "stop_details": {"type": "refusal", "category": None, "explanation": None} if stop == "refusal" else None,
                   "usage": {"input_tokens": 450, "output_tokens": 0 if stop == "refusal" else 260,
                             "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}
        return anthropic.types.Message.model_validate(message)


MOCK_CYCLE = ["oracle", "oracle", "oracle", "prose", "truncated", "refusal", "empty_objects", "error"]


def call_once(client, row, sample, args):
    params = request_params(row)
    if args.dry_run:
        params["_mock_kind"] = MOCK_CYCLE[(row["index"] + sample) % len(MOCK_CYCLE)]
        params["_mock_id"] = row["id"]
    started = time.monotonic()
    record = {"id": row["id"], "index": row["index"], "sample": sample, "mode": args.mode,
              "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "request": logged_request({k: v for k, v in params.items() if not k.startswith("_")}, row)}
    attempt = 0
    while True:
        attempt += 1
        try:
            import anthropic
            message = client.messages.create(**params)
            data = message.to_dict()
            record.update({"status": "ok", "attempts": attempt, "request_id": getattr(message, "_request_id", None),
                           "response": data, "stop_reason": data.get("stop_reason"),
                           "stop_details": data.get("stop_details"), "text": answer_text(data),
                           "usage": data.get("usage")})
            break
        except Exception as error:  # noqa: BLE001 - every failure is recorded, rate limits retried
            import anthropic
            retryable = isinstance(error, (anthropic.RateLimitError, anthropic.APIConnectionError,
                                           anthropic.InternalServerError)) or (
                isinstance(error, anthropic.APIStatusError) and error.status_code in (408, 409, 429, 500, 502, 503, 504, 529))
            record.update({"status": "error", "attempts": attempt, "error_type": type(error).__name__,
                           "error": str(error)[:2000],
                           "status_code": getattr(error, "status_code", None)})
            if retryable and attempt < args.max_attempts:
                retry_after = None
                response = getattr(error, "response", None)
                if response is not None:
                    try:
                        retry_after = float(response.headers.get("retry-after"))
                    except (TypeError, ValueError):
                        retry_after = None
                delay = retry_after if retry_after is not None else min(2 ** attempt, 120) + random.uniform(0, 1)
                time.sleep(delay)
                continue
            break
    record["seconds"] = round(time.monotonic() - started, 3)
    return record


def done_pairs(path):
    done = set()
    if path.exists():
        for line in open(path):
            record = json.loads(line)
            if record.get("status") == "ok":
                done.add((record["id"], record["sample"]))
    return done


def usage_cost(records):
    tin = sum((r.get("usage") or {}).get("input_tokens", 0) for r in records if r.get("status") == "ok")
    tout = sum((r.get("usage") or {}).get("output_tokens", 0) for r in records if r.get("status") == "ok")
    return tin, tout, tin * PRICE_IN + tout * PRICE_OUT


def estimate():
    """Offline estimate; input tokens measured with count_tokens when a key is available."""
    rows = load_inputs()
    text_chars = len(rows[0]["system"]) + len(rows[0]["user_text"])
    image_tokens = round(448 * 448 / 750)  # Anthropic vision rule of thumb: tokens ~ width * height / 750
    input_tokens = image_tokens + round(text_chars / 3.5) + 15
    source = "offline rule of thumb"
    key = load_key()
    if key:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        params = request_params(rows[0])
        counted = client.messages.count_tokens(model=MODEL, system=params["system"], messages=params["messages"])
        input_tokens, source = counted.input_tokens, "count_tokens on crop 0"
    calls = {"greedy": 64, "samples": 64 * 16}
    # Output: the answer itself is ~400 characters of JSON (Qwen SFT answers: mean 397, GT targets: mean 419),
    # roughly 150-200 tokens; Fable's always-on thinking at effort low adds an unknown amount, capped by
    # max_tokens = 512 for thinking + answer together.
    print(f"input tokens per call: {input_tokens} ({source}); output per call: ~200 (answer only) to 512 (cap)")
    total = 0.0
    for name, n in calls.items():
        low = n * (input_tokens * PRICE_IN + 200 * PRICE_OUT)
        high = n * (input_tokens * PRICE_IN + MAX_TOKENS * PRICE_OUT)
        total += high
        print(f"  {name:8s} {n:5d} calls: input {n * input_tokens:,} tok; cost ${low:.2f} - ${high:.2f}")
    print(f"  all 1088 calls: at most ${total:.2f} at list price ($8 / $40 per MTok)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("greedy", "samples"), required=True)
    parser.add_argument("--k", type=int, default=16, help="samples per crop in --mode samples")
    parser.add_argument("--limit", type=int, help="first N crops only (e.g. 1 for the first check)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=8, help="outer attempts per call for retryable errors")
    parser.add_argument("--max-cost-usd", type=float, default=60.0, help="stop submitting new calls beyond this")
    parser.add_argument("--dry-run", action="store_true", help="mocked responses; writes to dryrun/, no key needed")
    parser.add_argument("--out-dir", help="override the output folder (offline HTTP tests only)")
    parser.add_argument("--estimate", action="store_true",
                        help="print the cost estimate (exact input tokens via the free count_tokens endpoint if a key exists)")
    args = parser.parse_args()

    if args.estimate:
        estimate()
        return
    rows = load_inputs()[: args.limit] if args.limit else load_inputs()
    out_dir = Path(args.out_dir) if args.out_dir else HERE / ("dryrun" if args.dry_run else "raw")
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{args.mode}.jsonl"
    samples = range(1) if args.mode == "greedy" else range(args.k)
    done = done_pairs(path)
    todo = [(row, s) for row in rows for s in samples if (row["id"], s) not in done]
    print(f"{args.mode}: {len(rows)} crops x {len(samples)} = {len(rows) * len(samples)} calls; "
          f"{len(rows) * len(samples) - len(todo)} already done; {len(todo)} to run -> {path}")
    if not todo:
        return
    if args.dry_run:
        client = MockClient()
    else:
        import anthropic
        key = load_key()
        if key is None:
            raise SystemExit("No API key: set ANTHROPIC_API_KEY or create ~/.config/anthropic/api_key")
        client = anthropic.Anthropic(api_key=key, max_retries=4, timeout=300.0)
    previous = [json.loads(line) for line in open(path)] if path.exists() else []
    spent = usage_cost(previous)[2]
    lock = threading.Lock()
    counts = {"ok": 0, "error": 0}
    stop = threading.Event()

    def work(item):
        nonlocal spent
        if stop.is_set():
            return
        record = call_once(client, *item, args)
        with lock:
            with path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            counts[record["status"]] += 1
            if record["status"] == "ok":
                spent += usage_cost([record])[2]
            if spent > args.max_cost_usd:
                stop.set()
            n = counts["ok"] + counts["error"]
            if n % 16 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} done, ok {counts['ok']}, error {counts['error']}, "
                      f"est. cost so far ${spent:.2f}", flush=True)

    with futures.ThreadPoolExecutor(max_workers=1 if args.dry_run else args.concurrency) as pool:
        list(pool.map(work, todo))
    if stop.is_set():
        print(f"STOPPED: estimated cost ${spent:.2f} exceeded --max-cost-usd {args.max_cost_usd}")
    records = [json.loads(line) for line in open(path)]
    tin, tout, cost = usage_cost(records)
    print(f"file totals: {len(records)} records, input tokens {tin}, output tokens {tout}, est. cost ${cost:.2f}")


if __name__ == "__main__":
    main()
