"""Search the 64 validation crops for the most typical 'same crop, every model' example. Prints ranking + writes selection.json."""
import json
import numpy as np
from ex_common import *

M = load_models()
means = {k: float(np.mean([r["pq"] for r in M[k].values()])) for k in M}
print("dataset mean PQ:", {k: round(v, 3) for k, v in means.items()})
rows = []
for cid in MAN:
    img, lab, gids, gtb = crop(cid)
    info, agree = {}, True
    for k in M:
        r = M[k][cid]
        valid, boxes, _ = parse(r["text"], lab.shape[0])
        up, ug = match_pairs(boxes, gtb) if valid else (set(), set())
        btp, bfp = len(up), len(boxes) - len(up)
        ok = (btp == r["tp"] and bfp == r["fp"] and valid == bool(r["format_valid"]))
        agree &= ok
        info[k] = dict(pq=round(r["pq"], 3), tp=r["tp"], fp=r["fp"], fn=r["fn"], box_tp=btp, box_fp=bfp, valid=valid, agree=ok)
    pq = {k: info[k]["pq"] for k in M}
    order5 = pq["base9b"] < pq["fable"] < pq["sft9b"] < pq["rl9b"]
    order27 = pq["sft27b"] < pq["rl27b"] and pq["sft9b"] <= pq["sft27b"] and pq["rl9b"] <= pq["rl27b"]
    dist = float(np.mean([abs(pq[k] - means[k]) for k in M]))
    maxd = float(max(abs(pq[k] - means[k]) for k in M))
    rows.append(dict(id=cid, n_gt=len(gids), n_trunc=len(MAN[cid].get("truncated_instance_ids", [])), agree=agree,
                     order5=order5, order27=order27, base_valid=info["base9b"]["valid"], mean_abs_dist=round(dist, 3),
                     max_abs_dist=round(maxd, 3), models=info))
print("crops with box counts == logged mask counts for all 6 panels:", sum(r["agree"] for r in rows))
print("crops with order base<Fable<SFT<SFT+RL (9B):", sum(r["order5"] for r in rows))
cand = [r for r in rows if r["agree"] and r["order5"] and 5 <= r["n_gt"] <= 8]
cand.sort(key=lambda r: (not r["order27"], r["mean_abs_dist"]))
for r in cand:
    print(r["id"], "nGT", r["n_gt"], "trunc", r["n_trunc"], "o27", r["order27"], "baseValid", r["base_valid"], "dist", r["mean_abs_dist"], "max", r["max_abs_dist"],
          {k: (v["pq"], v["tp"], v["fp"], v["fn"]) for k, v in r["models"].items()})
json.dump(dict(means=means, candidates=cand, n_agree=sum(r["agree"] for r in rows), n_order5=sum(r["order5"] for r in rows), all=rows),
          open(FIGS / "selection.json", "w"), indent=1)
