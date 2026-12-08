"""Chance baseline for the 'pointed at' (box IoU >= 0.1 in >= 1 of 16 samples) and union@16 stages (CPU, read-only)."""
import sys
sys.path.insert(0, "/Users/conny/Desktop/RLVR/local-notes/outside-the-box-1126/analysis-miss-anatomy")
import common as C

crops = C.load_crops()
for arm in ["s9-h1c128", "g6x"]:
    sampled = C.load_sampled(arm, crops)
    def rate(transform, thr):
        tot = {"all": [0, 0], "nonsliver": [0, 0], "interior": [0, 0]}
        for i, c in enumerate(crops):
            src = crops[(i + 1) % len(crops)]["id"] if transform == "shift" else c["id"]
            boxes = [b for s in sampled[src]["samples"] if s["valid"] for b in s["boxes_px"]]
            if transform == "flip":   # rotate the crop's own boxes by 180 degrees: same count/size/density, wrong place
                boxes = [[128 - b[2], 128 - b[3], 128 - b[0], 128 - b[1]] for b in boxes]
            for g in c["gts"]:
                best = max([C.box_iou(b, g["box"]) for b in boxes] or [0.0])
                hit = best >= thr if thr < 0.5 else best > thr
                kinds = ["all"] + (["nonsliver"] if not g["sliver"] else []) + (["interior"] if not g["truncated"] else [])
                for k in kinds:
                    tot[k][0] += hit; tot[k][1] += 1
        return {k: round(v[0] / v[1], 3) for k, v in tot.items()}
    for thr in (0.1, 0.3, 0.5):
        print(arm, f"IoU{'>=' if thr < 0.5 else '>'}{thr}", "actual", rate("none", thr), "| 180deg-rotated own boxes", rate("flip", thr), "| other crop's boxes", rate("shift", thr))
