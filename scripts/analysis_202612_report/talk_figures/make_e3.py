"""e3: six nuclei that neither the 9B SFT start nor continued SFT ever boxed in 16 samples ("stuck" group in q5-sft-misses/nuclei.csv).
Categories are assigned here from the csv features (sliver flag, touching flag, contrast, shape) and a visual check.
    /Users/conny/miniconda3/bin/python make_e3.py"""
import csv
import json
from ex_common import *

CSV = NOTES / "paper-1119/analysis/q5-sft-misses/nuclei.csv"
ROWS = {(r["id"], int(r["gid"])): r for r in csv.DictReader(open(CSV))}
PICKS = [("TCGA-21-5786-01Z-00-DX1_x128_y768", 425, "cut by the crop edge"),
         ("TCGA-B0-5710-01Z-00-DX1_x384_y128", 110, "cut by the crop edge"),
         ("TCGA-B0-5710-01Z-00-DX1_x512_y128", 132, "touching a neighbour"),
         ("TCGA-21-5786-01Z-00-DX1_x0_y768", 10, "touching a neighbour"),
         ("TCGA-G9-6363-01Z-00-DX1_x512_y384", 313, "faint"),
         ("TCGA-21-5786-01Z-00-DX1_x128_y768", 436, "elongated")]
WIN, S = 64, 7
panels, info = [], []
for k, (cid, gid, label) in enumerate(PICKS, 1):
    r = ROWS[(cid, gid)]
    assert r["group"] == "stuck" and r["hits_start"] == "0" and r["hits_sft"] == "0"
    img, lab, gids, _ = crop(cid)
    H = lab.shape[0]
    cy, cx = np.argwhere(lab == gid).mean(0)
    y0 = int(min(max(0, round(cy - WIN / 2)), H - WIN))
    x0 = int(min(max(0, round(cx - WIN / 2)), H - WIN))
    sub, sl = img[y0:y0 + WIN, x0:x0 + WIN], lab[y0:y0 + WIN, x0:x0 + WIN]
    pil = upscale(sub, S)
    for g in np.unique(sl[sl > 0]):
        if g != gid:
            pil = paint(pil, edge_big(sl == g, S, 3), "#ffffff")
    pil = paint(pil, edge_big(sl == gid, S, 6), MISS, halo=2)
    pil.save(FIGS / f"e3_{k}.png")
    panels.append(pil)
    info.append(dict(file=f"e3_{k}.png", crop_id=cid, gid=gid, label=label, window_xyxy_in_crop=[x0, y0, x0 + WIN, y0 + WIN],
                     area_px=int(r["area"]), sliver=r["sliver"], truncated_by_crop_edge=r["edge"], touching=r["touching"],
                     contrast=round(float(r["contrast"]), 1), hits_start_of_16=0, hits_more_sft_of_16=0,
                     best_box_iou_more_sft=float(r["best_iou_sft"])))
PW, gap, pad, cap = panels[0].width, 30, 30, 96
W, Hh = pad * 2 + 6 * PW + 5 * gap, pad + PW + cap
cv = Image.new("RGB", (W, Hh), hexrgb(PAPER))
d = ImageDraw.Draw(cv)
f = font(40, True)
for k, (p, i) in enumerate(zip(panels, info)):
    x = pad + k * (PW + gap)
    cv.paste(p, (x, pad))
    d.text((x + PW / 2, pad + PW + cap / 2 - 4), i["label"], font=f, fill=hexrgb(INK), anchor="mm")
cv.save(FIGS / "e3_stuck_examples.png", dpi=(200, 200))
json.dump(dict(source=str(CSV), size=cv.size, panel_size=panels[0].size, panels=info), open(FIGS / "e3_manifest_part.json", "w"), indent=1)
print(cv.size)
