import json
from pathlib import Path
R = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/trustmix_20261104")
GA = Path("/Users/conny/Desktop/RLVR/local-notes/next-phase-20261104/gap-analysis-1105")
P = {"H2 final (MoNuSeg-only SFT, 512 st)": R/"r0-h2final-val170-cap8", "G7 (H2@128+GRPO)": R/"r0-g7final-val170-cap8",
     "S2 final (trustmix SFT, 512 st)": R/"e-s2final-val170-cap8", "S2@256": R/"dbx/dbx-suite-s2c256/val170-cap8",
     "sftctl s42": GA/"fasrc-suites-1107/sftctl", "G2 pq s42": R/"e-g2final-val170-cap8", "G5 wpq s42": R/"e-g5final-val170-cap8",
     "G5 wpq s43": R/"dbx/dbx5-suite-g5s43-wpq/val170-cap8", "G16 s43": R/"dbx/dbx5-suite-g6s43-g16/val170-cap8"}
rows = [json.loads(l) for l in open("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/data/trustmix_v2/validation.jsonl")]
DS = {r["id"]: r["dataset"] for r in rows}
for name, p in P.items():
    c = next(p.glob("**/completions.jsonl"))
    agg = {}
    for l in open(c):
        r = json.loads(l); d = DS[r["id"]]
        a = agg.setdefault(d, [0, 0, 0, 0]); a[0] += r["tp"]; a[1] += r["fp"]; a[2] += r["fn"]; a[3] += r["pred_count"]
    print(f"{name:36s} " + "  ".join(f"{d}: {a[0]}/{a[1]}/{a[2]} R {a[0]/(a[0]+a[2]):.2f}" for d, a in sorted(agg.items())))
