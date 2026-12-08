"""Count calibration on 256 px tiles (eval96, greedy) and 170-suite (128 px, cap 8): emitted vs GT count."""
import json, glob
from pathlib import Path
import numpy as np
VL = Path("/Users/conny/Desktop/RLVR/local-notes/next-phase-20261104/vision-lora-1106/results")
R = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/trustmix_20261104")
def calib(path, label):
    gt, pr, ds, tp = [], [], [], []
    for l in open(path):
        r = json.loads(l)
        gt.append(r["gt_count"]); pr.append(r["pred_count"]); tp.append(r["tp"])
        ds.append(r.get("dataset") or r["id"].split("_")[0])
    gt, pr, tp = map(np.array, (gt, pr, tp)); ds = np.array(ds)
    s = np.polyfit(gt, pr, 1); cc = np.corrcoef(gt, pr)[0, 1]
    print(f"{label}: tiles {len(gt)} GT {gt.sum()} pred {pr.sum()} TP {tp.sum()} | pred = {s[0]:.2f}*gt + {s[1]:.1f}, corr {cc:.2f}")
    for d in sorted(set(ds)):
        m = ds == d
        if m.sum() > 3:
            sd = np.polyfit(gt[m], pr[m], 1)
            print(f"     {d:10s} n={m.sum():3d} GT {gt[m].sum():5d} pred {pr[m].sum():5d} TP {tp[m].sum():5d} recall {tp[m].sum()/gt[m].sum():.2f} slope {sd[0]:.2f} corr {np.corrcoef(gt[m], pr[m])[0,1]:.2f}")
for f in sorted(glob.glob(str(VL / "*-eval96/after/completions.jsonl"))):
    calib(f, Path(f).parts[-3].replace("-27b896-trustmix256-sft", ""))
for name, p in {"S2@256 val170": R/"dbx/dbx-suite-s2c256/val170-cap8/after/completions.jsonl",
                "G5 s42 val170": R/"e-g5final-val170-cap8/after/completions.jsonl",
                "sftctl s42 val170": Path("/Users/conny/Desktop/RLVR/local-notes/next-phase-20261104/gap-analysis-1105/fasrc-suites-1107/sftctl/after/completions.jsonl"),
                "S2@256 dense192": R/"dbx/dbx-suite-s2c256/dense192-cap32/after/completions.jsonl"}.items():
    if p.exists(): calib(p, name)
    else: print("missing", p)
