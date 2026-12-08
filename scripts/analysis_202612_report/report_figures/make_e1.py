"""e1: one validation crop, every model. Panels: raw, GT, 9B base, Fable, 9B SFT, 9B SFT+RL, 27B SFT, 27B SFT+RL; plus a 5-panel strip.
Also e1b: a second crop (secondary example, fails the base<Fable ordering) where RL removes the SFT model's false alarms.
    /Users/conny/miniconda3/bin/python make_e1.py"""
import json
from ex_common import *

CID = "TCGA-AR-A1AS-01Z-00-DX1_x256_y128"   # chosen by select_crop.py (only crop meeting every criterion with base valid)
CID_B = "TCGA-G9-6363-01Z-00-DX1_x384_y384"  # secondary: SFT 5/2/3 -> SFT+RL 5/0/3 on the 9B
S = 7
M = load_models()
man = {}


def gt_panel(cid, bw, tag=True):
    img, lab, gids, _ = crop(cid)
    pil = upscale(img, S)
    for g in gids:
        pil = paint(pil, edge_big(lab == g, S, bw), "#ffffff", halo=1)
    if tag:
        pil = strip(pil, "%d annotated nuclei (ground truth)" % len(gids))
    return pil, len(gids)


def run(cid, prefix, keys, bw=6):
    img, lab, gids, _ = crop(cid)
    out = {"crop_id": cid, "n_true_nuclei": len(gids), "panels": {}}
    upscale(img, S).save(FIGS / f"{prefix}_raw.png")
    g, n = gt_panel(cid, bw)
    g.save(FIGS / f"{prefix}_gt.png")
    for k in keys:
        r = M[k][cid]
        pil, c = overlay_panel(cid, r["text"], S=S, bw=bw)
        assert c["found"] == r["tp"] and c["false_alarms"] == r["fp"] and c["missed"] == r["fn"], (k, c, r["tp"], r["fp"], r["fn"])
        pil.save(FIGS / f"{prefix}_{k}.png")
        out["panels"][k] = dict(label=MODELS[k][0], file=f"{prefix}_{k}.png", source=str(MODELS[k][1]), **c,
                                logged_mask_tp_fp_fn=[r["tp"], r["fp"], r["fn"]], crop_pq=round(r["pq"], 3),
                                dataset_mean_pq=round(sum(x["pq"] for x in M[k].values()) / 64, 3))
    return out


def strip_fig(cid, name, cols, bw=9, PW=640):
    """cols = [(key or 'gt', label, colour)]; labels above, counts strip below each panel, on paper background."""
    gap, top, pad = 36, 96, 28
    panels = []
    for k, label, colour in cols:
        if k == "gt":
            p, _ = gt_panel(cid, bw)
        else:
            p, _ = overlay_panel(cid, M[k][cid]["text"], S=S, bw=bw)
        panels.append(p.resize((PW, round(p.height * PW / p.width)), Image.LANCZOS))
    W = pad * 2 + len(cols) * PW + (len(cols) - 1) * gap
    H = top + panels[0].height + pad
    canvas = Image.new("RGB", (W, H), hexrgb(PAPER))
    d = ImageDraw.Draw(canvas)
    f = font(46, bold=True)
    for i, ((k, label, colour), p) in enumerate(zip(cols, panels)):
        x = pad + i * (PW + gap)
        d.rectangle([x, top - 14, x + PW, top - 6], fill=hexrgb(colour))
        d.text((x + PW / 2, (top - 14) / 2 + 4), label, font=f, fill=hexrgb(INK), anchor="mm")
        canvas.paste(p, (x, top))
    canvas.save(FIGS / name, dpi=(200, 200))
    return canvas.size


man["e1"] = run(CID, "e1", list(MODELS))
man["e1"]["strip_size"] = strip_fig(CID, "e1_same_crop_models.png", [("gt", "Ground truth", INK), ("base9b", "9B, no training", C_BASE),
                                    ("fable", "Claude Fable 5.2", C_FABLE), ("sft9b", "9B after SFT", C_SFT), ("rl9b", "9B after SFT + RL", C_RL)])
man["e1_27b_strip_size"] = strip_fig(CID, "e1_same_crop_27b.png", [("gt", "Ground truth", INK), ("sft27b", "27B after SFT", C_SFT), ("rl27b", "27B after SFT + RL", C_RL)])
man["e1b"] = run(CID_B, "e1b", ["sft9b", "rl9b", "sft27b", "rl27b"])
man["e1b"]["strip_size"] = strip_fig(CID_B, "e1b_rl_removes_false_alarms.png", [("gt", "Ground truth", INK), ("sft9b", "9B after SFT", C_SFT), ("rl9b", "9B after SFT + RL", C_RL)])
json.dump(man, open(FIGS / "e1_manifest_part.json", "w"), indent=1)
print(json.dumps(man, indent=1)[:3000])
