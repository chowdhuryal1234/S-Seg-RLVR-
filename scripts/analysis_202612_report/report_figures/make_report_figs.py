"""Assemble the numbered report figures (white background) from the re-rendered talk figures in this folder.

    /Users/conny/miniconda3/bin/python make_report_figs.py

Run make_charts.py and make_e1..e4.py first. Writes ../fig*.png. Validation crops only; no new numbers.
"""
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
INK, INK2, RULE = (29, 27, 46), (95, 92, 107), (231, 227, 218)
HEL = "/System/Library/Fonts/HelveticaNeue.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"


def font(size, bold=False, mono=False):
    return ImageFont.truetype(MONO if mono else HEL, size, index=1 if bold and not mono else 0)


def pipeline():
    """Fig 1: crop -> text answer -> boxes and points -> SAM masks."""
    P, GAP, TOP, BOT = 896, 300, 120, 40
    raw, boxes, masks = (Image.open(HERE / f"e4_pipeline_{k}.png").convert("RGB") for k in ("raw", "boxes", "masks"))
    text = Image.new("RGB", (P, P), (246, 245, 241))
    d = ImageDraw.Draw(text)
    lines = (HERE / "e4_answer_text.txt").read_text().splitlines()
    # shorten long coordinates so the text fits the panel
    short = []
    for ln in lines:
        short.append(ln.replace("320.3125", "320").replace("460.9375", "461").replace("54.6875", "55")
                     .replace("390.625", "391").replace("609.375", "609").replace("39.0625", "39")
                     .replace("546.875", "547").replace("15.625", "16").replace("132.8125", "133")
                     .replace("140.625", "141").replace("281.25", "281").replace("320.3125", "320")
                     .replace("203.125", "203").replace("234.375", "234"))
    y = 70
    out = []
    for ln in short:
        m = re.match(r'(\s*)(\{"box":\[[^\]]*\],)("point":.*)', ln)
        out += [m.group(1) + m.group(2), m.group(1) + "  " + m.group(3)] if m else [ln]
    for ln in out:
        d.text((50, y), ln, font=font(44, mono=True), fill=INK)
        y += 66
    panels = [(raw, "(a) Input crop"), (text, "(b) VLM output (text)"), (boxes, "(c) Boxes + points"),
              (masks, "(d) SAM 2.1 masks")]
    arrows = ["Qwen VLM\n(LoRA, trained)", "parse\ncoordinates", "SAM 2.1\n(frozen)"]
    W = 4 * P + 3 * GAP
    H = TOP + P + BOT
    cv = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(cv)
    for i, (img, title) in enumerate(panels):
        x = i * (P + GAP)
        cv.paste(img.resize((P, P)), (x, TOP))
        d.rectangle([x, TOP, x + P - 1, TOP + P - 1], outline=RULE, width=3)
        d.text((x + P / 2, TOP / 2), title, font=font(54, bold=True), fill=INK, anchor="mm")
    for i, lab in enumerate(arrows):
        x0 = i * (P + GAP) + P + 20
        x1 = x0 + GAP - 40
        yc = TOP + P / 2
        d.line([x0, yc, x1 - 30, yc], fill=INK, width=8)
        d.polygon([(x1, yc), (x1 - 40, yc - 24), (x1 - 40, yc + 24)], fill=INK)
        d.multiline_text(((x0 + x1) / 2, yc - 40), lab, font=font(42), fill=INK2, anchor="md", align="center")
    cv.save(OUT / "fig1_pipeline.png", dpi=(300, 300))


def copy(src, dst):
    shutil.copy(HERE / src, OUT / dst)


pipeline()
copy("c1_ladder_pq.png", "fig2_pq_by_stage.png")
copy("e1_same_crop_models.png", "fig3_example_one_crop_all_models.png")
copy("c3_found_vs_false.png", "fig4_found_vs_false_alarms.png")
copy("e1b_rl_removes_false_alarms.png", "fig5_example_rl_removes_false_alarms.png")
copy("c4_coverage.png", "fig6_coverage_16_samples.png")
copy("c2_rq_sq_stages.png", "fig7_rq_vs_sq.png")
copy("c7_gap_to_ceiling.png", "fig8_gap_to_ceiling.png")
copy("c6_never_found.png", "figA1_never_found.png")
copy("e3_stuck_examples.png", "figA2_never_found_examples.png")
copy("e2_grpo_group.png", "figA3_grpo_group.png")
print(sorted(p.name for p in OUT.glob("fig*.png")))
