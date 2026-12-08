"""Draw predicted boxes/points against GT boxes for a few crops (project venv).

    $PY overlays.py raw/greedy.jsonl overlays/greedy.png [--crops 0,5,12,...]

Each panel: the 128 px crop shown at 4x. GT boxes from the instance mask in green (thin dashed for edge
slivers), predicted boxes in magenta with the point as a dot, after the same parse/convert as scoring
(normalized 1000 frame -> 128 px). Title: crop index, GT count, predicted count, box-IoU>0.5 matches.
An invalid answer is shown as "INVALID" with the first characters of the text.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402  (pins nucleus_rl to the tooling worktree, imports support_eval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("out")
    parser.add_argument("--crops", help="comma-separated manifest indices (default: 12 spread over the set)")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--text-field", default="text", help="field holding the answer (e.g. 'text')")
    args = parser.parse_args()
    import numpy as np
    from PIL import Image, ImageDraw

    rows = score.prepared_rows()
    raw = {}
    for line in open(args.raw):
        r = json.loads(line)
        if r.get("sample", 0) == args.sample and (r.get("status", "ok") == "ok" or r["id"] not in raw):
            raw[r["id"]] = r
    picks = [int(x) for x in args.crops.split(",")] if args.crops else list(range(0, 64, 6))[:12]
    scale, pad, cols = 4, 24, 4
    tile = 128 * scale
    nrows = (len(picks) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, nrows * (tile + pad) + pad), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"{Path(args.raw).name}: GT boxes green (thin = edge sliver), predicted boxes/points magenta",
              fill="black")
    for n, i in enumerate(picks):
        row = rows[i]
        rec = raw.get(row["id"])
        text = score.text_of(rec) if rec and "status" in rec else (rec or {}).get(args.text_field, "")
        image = Image.open(row["image_path"]).convert("RGB").resize((tile, tile), Image.NEAREST)
        ox, oy = (n % cols) * tile, pad + (n // cols) * (tile + pad)
        canvas.paste(image, (ox, oy + pad))
        mask = np.asarray(Image.open(row["mask_path"]))
        gt = score.support_eval.gt_instances(mask, row.get("edge_sliver_instance_ids"), row.get("truncated_instance_ids"))

        def rect(box, color, width):
            x0, y0, x1, y1 = (v * scale for v in box)
            draw.rectangle([ox + x0, oy + pad + y0, ox + x1 - 1, oy + pad + y1 - 1], outline=color, width=width)

        for g in gt:
            rect(g["box"], (0, 255, 0), 1 if g["sliver"] else 3)
        parsed = score.parse_completion(text, width=1000, height=1000, max_objects=8)
        if parsed.valid:
            converted, _ = score.objects_to_original(parsed.objects, (1000, 1000), (128, 128))
            for o in converted:
                rect(o.box, (255, 0, 255), 2)
                px, py = (v * scale for v in o.point)
                draw.ellipse([ox + px - 4, oy + pad + py - 4, ox + px + 4, oy + pad + py + 4], fill=(255, 0, 255))
            hits = score.support_eval.match([list(o.box) for o in converted], [g["box"] for g in gt], 0.5)
            title = f"#{i} GT {len(gt)}  pred {len(converted)}  box-hit {len(hits)}"
        else:
            title = f"#{i} GT {len(gt)} INVALID {(rec or {}).get('stop_reason') or ''}: {text[:40]!r}"
        draw.text((ox + 4, oy + 6), title, fill="black")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(args.out)

if __name__ == "__main__":
    main()
