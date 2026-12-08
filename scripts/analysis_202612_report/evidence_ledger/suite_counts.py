import json, sys
from pathlib import Path
R = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/trustmix_20261104")
GA = Path("/Users/conny/Desktop/RLVR/local-notes/next-phase-20261104/gap-analysis-1105")
paths = {
 "S2@256": R/"dbx/dbx-suite-s2c256/val170-cap8",
 "S4@256": R/"dbx/dbx-suite-s4c256/val170-cap8",
 "S2final": R/"e-s2final-val170-cap8",
 "sftctl s42 (FASRC)": GA/"fasrc-suites-1107/sftctl",
 "sftctl s43 (dbx)": GA/"dbx7-suites/sftctl-s43",
 "G2 pq s42": R/"e-g2final-val170-cap8",
 "G4 pq s43 from S4": R/"e-g4final-val170-cap8",
 "G5 wpq s42": R/"e-g5final-val170-cap8",
 "G5 wpq s43": R/"dbx/dbx5-suite-g5s43-wpq/val170-cap8",
 "G6 G16 s42": R/"e-g6final-val170-cap8",
 "G16 s43": R/"dbx/dbx5-suite-g6s43-g16/val170-cap8",
 "G16 s44": R/"dbx/dbx5-suite-g6s44-g16/val170-cap8",
 "gt1": GA/"fasrc-suites-1107/gt1",
 "gt2": GA/"fasrc-suites-1107/gt2",
 "gt3": GA/"fasrc-suites-1107/gt3",
 "H2 final": R/"r0-h2final-val170-cap8",
 "G7 final": R/"r0-g7final-val170-cap8",
}
for name, p in paths.items():
    # find completions
    cands = list(p.glob("**/completions.jsonl"))
    if not cands:
        print(f"{name:22s} MISSING {p}"); continue
    c = cands[0]
    tp=fp=fn=0; pq=[]; n=0; bydata={}
    for l in open(c):
        r=json.loads(l); n+=1
        tp+=r.get("tp",0); fp+=r.get("fp",0); fn+=r.get("fn",0); pq.append(r.get("pq",0.0))
        ds = r.get("dataset") or r["id"].split("_")[0]
        d=bydata.setdefault(ds,[0,0,0,0]); d[0]+=r.get("tp",0); d[1]+=r.get("fp",0); d[2]+=r.get("fn",0); d[3]+=1
    print(f"{name:22s} n={n} PQ {sum(pq)/len(pq):.4f} TP/FP/FN {tp}/{fp}/{fn}  file={c.relative_to(c.parents[3])}")
