"""e2: one GRPO group. First 8 of the 16 sampled answers (T=1) of the 9B SFT start (q2a arm s9-h1c128) on one validation crop.
Score under each panel = box-level RQ = TP/(TP+FP/2+FN/2) from greedy one-to-one box IoU>0.5 matches (illustration of the reward;
training used mask-level PQ after SAM).   /Users/conny/miniconda3/bin/python make_e2.py"""
import json
from ex_common import *

CID = "TCGA-AR-A1AS-01Z-00-DX1_x256_y128"
SRC = Q2A / "s9-h1c128/samples.jsonl"
texts = {s["id"]: s for s in jl(SRC)}[CID]["texts"][:8]
img, lab, gids, gtb = crop(CID)
S, PW, gap, pad, cap = 7, 560, 30, 30, 150
panels, info = [], []
for t in texts:
    pil, c = overlay_panel(CID, t, S=S, bw=9, tag=False)
    tp, fp, fn = c["found"], c["false_alarms"], c["missed"]
    rq = tp / (tp + fp / 2 + fn / 2) if c["valid"] and (tp + fp + fn) else 0.0
    panels.append(pil.resize((PW, PW), Image.LANCZOS))
    info.append(dict(valid=c["valid"], found=tp, false_alarms=fp, missed=fn, score_box_rq=round(rq, 3)))
mean = float(np.mean([i["score_box_rq"] for i in info]))
foot = 110
W = pad * 2 + 4 * PW + 3 * gap
H = pad + 2 * (PW + cap) + foot
cv = Image.new("RGB", (W, H), hexrgb(PAPER))
d = ImageDraw.Draw(cv)
f_s, f_c, f_t, f_f = font(46, True), font(27), font(32, True), font(44, True)
for k, (p, i) in enumerate(zip(panels, info)):
    x, y = pad + (k % 4) * (PW + gap), pad + (k // 4) * (PW + cap)
    cv.paste(p, (x, y))
    above = i["score_box_rq"] > mean
    i["tag"] = "above average: reinforce" if above else "below average: discourage"
    col = "#0f9d4a" if above else C_RL
    d.text((x, y + PW + 14), "score %.2f" % i["score_box_rq"], font=f_s, fill=hexrgb(INK))
    d.text((x + PW, y + PW + 34), "%d hit, %d false, %d missed" % (i["found"], i["false_alarms"], i["missed"]), font=f_c, fill=hexrgb(GREY2), anchor="ra")
    d.rounded_rectangle([x, y + PW + 80, x + PW, y + PW + 80 + 50], radius=10, fill=hexrgb(col))
    d.text((x + PW / 2, y + PW + 105), i["tag"], font=f_t, fill=(255, 255, 255), anchor="mm")
d.text((W / 2, H - foot / 2 - 4), "group average score %.2f      green box = hit    orange box = false alarm    yellow outline = missed nucleus" % mean,
       font=font(36, True), fill=hexrgb(INK), anchor="mm")
cv.save(FIGS / "e2_grpo_group.png", dpi=(200, 200))
json.dump(dict(crop_id=CID, source=str(SRC), arm="s9-h1c128 (9B SFT start, checkpoint 128)", samples_used="first 8 of 16 (indices 0-7)",
               n_true_nuclei=len(gids), group_mean=round(mean, 3), panels=info, size=cv.size), open(FIGS / "e2_manifest_part.json", "w"), indent=1)
print(cv.size, mean, info)
