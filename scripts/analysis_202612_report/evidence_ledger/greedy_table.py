import json, sys
from pathlib import Path
R = Path("/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020")
runs = sys.argv[1:] or sorted(p.name for p in R.iterdir() if p.is_dir())
def summ(p):
    s = json.load(open(p))
    d = s.get("instance_diagnostics") or {}
    ac = s.get("answer_cap") or {}
    return (s.get("mean_pq"), d.get("total_tp", ac.get("pooled_tp")), d.get("total_fp", ac.get("pooled_fp")),
            d.get("total_fn", ac.get("pooled_fn")), d.get("total_pred_count"), s.get("invalid_completions"), d.get("count_mae"))
for r in runs:
    rd = R / r
    rows = []
    for st in ["before"] + [f"evaluations/{e.name}" for e in sorted((rd/"evaluations").glob("step-*"), key=lambda x:int(x.name.split('-')[1]))] if (rd/"evaluations").exists() else ["before"]:
        pass
    stages = ["before"]
    if (rd/"evaluations").exists():
        stages += [f"evaluations/{e.name}" for e in sorted((rd/"evaluations").glob("step-*"), key=lambda x:int(x.name.split('-')[1]))]
    stages += ["after"]
    prog = rd/"progress.json"
    pj = json.load(open(prog)) if prog.exists() else {}
    print(f"== {r}  progress step={pj.get('step')} stop={pj.get('stop_reason')} status={pj.get('status')}")
    for st in stages:
        p = rd/st/"summary.json"
        if p.exists():
            try:
                pq,tp,fp,fn,npred,inv,mae = summ(p)
                print(f"   {st:24s} PQ {pq:.4f} TP {tp} FP {fp} FN {fn} pred {npred} invalid {inv} countMAE {mae}")
            except Exception as e:
                print("   ", st, "ERR", e)
