"""SAM-mask check of the voting analysis: does the box-level picture hold for real PQ? CPU only.

    /Users/conny/Desktop/RLVR/S-Seg-RLVR-/.venv/bin/python -I -B sam_check.py  ->  sam_results.json

Same frozen SAM2.1-tiny as training (checkpoint sha256 7402e0d8..., config sam2.1_hiera_t), run on CPU in float32 via
nucleus_rl.segmenter.FrozenSAM2 from tooling-worktree-20261113 (imported read-only, no bytecode written). Step 0
re-scores every greedy completion file used here and checks per-crop TP/FP/FN and PQ against the logged GPU values.

Voted answer for threshold m: clusters of voting_threshold.cluster() with votes >= m; each cluster prompts SAM with its
median box and the median of its members' points (clipped into the box), exactly as one answer object would. A
cluster's mask does not depend on m (SAM decodes each object independently), so each cluster is decoded once and
the instance map for m is nucleus_rl.rewards.masks_to_instances over the kept masks; PQ from instance_metrics.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORKTREE = "/Users/conny/Desktop/RLVR/tooling-worktree-20261113"
CKPT = "/Users/conny/Desktop/RLVR/S-Seg-RLVR-/checkpoints/sam2.1_hiera_tiny.pt"
sys.path.insert(0, WORKTREE)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

spec = importlib.util.spec_from_file_location("vt", HERE / "voting_threshold.py")
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)

from nucleus_rl.rewards import masks_to_instances, instance_metrics  # noqa: E402
from nucleus_rl.segmenter import FrozenSAM2  # noqa: E402

VOTE_ARMS = ["s9-h1c128", "g6x", "g8x", "c2x", "q3a-obj025", "q3a-obj050", "s27-h2c128", "g7"]
GREEDY_KEYS = [("s9-h1c128", "final"), ("g6x", "final"), ("g8x", "final"), ("c2x", "final"), ("q3a-obj025", "final"),
               ("q3a-obj050", "final"), ("g8r", "final"), ("g12", "final"), ("s27-h2c128", "final"), ("g7", "final"),
               ("g7r", "final"), ("g9", "final"), ("g7b", "final")]
K = vt.K
B = 2000


def samples_with_points(arm, crops):
    texts = {t["id"]: t["texts"] for t in map(json.loads, open(vt.Q2A / arm / "samples.jsonl"))}
    out = {}
    for cid, c in crops.items():
        boxes, points = [], []
        for text in texts[cid]:
            valid, objs = vt.parse_completion(text, width=1000, height=1000, max_objects=8)
            sx, sy = c["size"][0] / 1000, c["size"][1] / 1000
            boxes.append([[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b, _ in objs] if valid else [])
            points.append([[p[0] * sx, p[1] * sy] for _, p in objs] if valid else [])
        out[cid] = (boxes, points)
    return out


def fused_point(box, pts):
    x, y = np.median(np.asarray(pts, float), 0)
    eps = 1e-3
    return [float(min(max(x, box[0]), box[2] - eps)), float(min(max(y, box[1]), box[3] - eps))]


def decode(sam, prompts):
    """Raw masks and scores, one independent SAM call per object (as FrozenSAM2.predict does)."""
    masks, scores = [], []
    with sam.torch.inference_mode():
        for box, point in prompts:
            m, q, _ = sam.predictor.predict(point_coords=np.asarray([point], dtype=np.float32),
                                            point_labels=np.asarray([1], dtype=np.int32),
                                            box=np.asarray(box, dtype=np.float32), multimask_output=False,
                                            normalize_coords=True)
            masks.append(m[0].astype(bool))
            scores.append(float(q[0]))
    return masks, scores


def metrics(masks, scores, gt):
    shape = gt.shape
    inst = masks_to_instances(np.stack(masks) if masks else np.zeros((0, *shape), bool),
                              scores=np.asarray(scores) if masks else None)
    m = instance_metrics(inst, gt)
    return {"pq": m["pq"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "iou_sum": m["pq"] * (m["tp"] + .5 * m["fp"] + .5 * m["fn"])}


def main():
    t0 = time.time()
    crops = vt.load_crops()
    ids = list(crops)
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(vt.DATA / "validation.jsonl")}
    images = {c: Image.open(vt.DATA / rows[c]["image_path"]).convert("RGB") for c in ids}
    gts = {c: np.asarray(Image.open(vt.DATA / rows[c]["mask_path"])) for c in ids}
    sam = FrozenSAM2(CKPT, device="cpu")
    meta = {k: v for k, v in sam.metadata.items() if k != "parameters_before"}

    samp = {a: samples_with_points(a, crops) for a in VOTE_ARMS}
    clus = {a: {c: vt.cluster(samp[a][c][0]) for c in ids} for a in VOTE_ARMS}
    greedy_rows = {}
    for arm, tag in GREEDY_KEYS:
        path = vt.GREEDY[arm][tag] / "completions.jsonl"
        greedy_rows[(arm, tag)] = {r["id"]: r for r in map(json.loads, open(path))}

    per = {a: {"pq": np.zeros((K, len(ids))), "tp": np.zeros((K, len(ids))), "fp": np.zeros((K, len(ids))),
               "fn": np.zeros((K, len(ids))), "iou_sum": np.zeros((K, len(ids)))} for a in VOTE_ARMS}
    gper = {k: {"pq": np.zeros(len(ids)), "tp": np.zeros(len(ids)), "fp": np.zeros(len(ids)),
                "fn": np.zeros(len(ids)), "iou_sum": np.zeros(len(ids))} for k in GREEDY_KEYS}
    check = {f"{a}:{t}": {"crops_tp_fp_fn_mismatch": 0, "max_abs_dpq": 0.0} for a, t in GREEDY_KEYS}
    decodes = 0
    for c_i, cid in enumerate(ids):
        img, gt = images[cid], gts[cid]
        sam.predictor.set_image(np.asarray(img).copy())
        # step 0: greedy answers, re-scored on CPU and checked against the logged GPU metrics
        for key in GREEDY_KEYS:
            r = greedy_rows[key][cid]
            valid, objs = vt.parse_completion(r["text"], width=1000, height=1000, max_objects=8)
            sx, sy = img.size[0] / 1000, img.size[1] / 1000
            prompts = [([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], [p[0] * sx, p[1] * sy]) for b, p in objs] \
                if valid else []
            masks, scores = decode(sam, prompts)
            decodes += len(prompts)
            m = metrics(masks, scores, gt)
            for k in m:
                gper[key][k][c_i] = m[k]
            ch = check[f"{key[0]}:{key[1]}"]
            ch["crops_tp_fp_fn_mismatch"] += (m["tp"], m["fp"], m["fn"]) != (r["tp"], r["fp"], r["fn"])
            ch["max_abs_dpq"] = max(ch["max_abs_dpq"], abs(m["pq"] - r["pq"]))
        # voted answers
        for a in VOTE_ARMS:
            boxes, points = samp[a][cid]
            flat_pts = [p for ps in points for p in ps]
            cl = clus[a][cid]
            prompts = [(x["box"], fused_point(x["box"], [flat_pts[i] for i in x["members"]])) for x in cl]
            masks, scores = decode(sam, prompts)
            decodes += len(prompts)
            votes = np.array([x["votes"] for x in cl])
            for m_ in range(1, K + 1):
                keep = np.flatnonzero(votes >= m_) if len(cl) else []
                mm = metrics([masks[i] for i in keep], [scores[i] for i in keep], gt)
                for k in mm:
                    per[a][k][m_ - 1, c_i] = mm[k]
        if c_i % 8 == 7:
            print(f"crop {c_i + 1}/64, {decodes} decodes, {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(B)]).astype(float)

    def pooled(d, w):  # d: dict of arrays (..., crops)
        tp, fp, fn, iou = (d[k] @ w.T for k in ("tp", "fp", "fn", "iou_sum"))
        return iou / (tp + .5 * fp + .5 * fn)

    def meanpq(d, w):
        return (d["pq"] @ w.T) / w.sum(1)

    def ci(x):
        return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]

    one = np.ones((1, len(ids)))
    out = {"sam": meta, "device": "cpu (float32); training/eval used CUDA bf16 autocast",
           "greedy_rescore_check": check, "decodes": decodes, "seconds": round(time.time() - t0, 1),
           "greedy": {}, "voting": {}, "comparisons": {}}
    for key in GREEDY_KEYS:
        d = gper[key]
        out["greedy"][f"{key[0]}:{key[1]}"] = {
            "mean_pq": round(float(d["pq"].mean()), 4), "pooled_pq": round(float(pooled(d, one)[0]), 4),
            "tp": int(d["tp"].sum()), "fp": int(d["fp"].sum()), "fn": int(d["fn"].sum())}
    for a in VOTE_ARMS:
        d = per[a]
        mp = d["pq"].mean(1)
        pp = pooled(d, one)[:, 0]
        best = int(np.argmax(mp))
        # leave-one-crop-out choice of m by mean PQ
        cv = []
        chosen = []
        for c_i in range(len(ids)):
            others = (d["pq"].sum(1) - d["pq"][:, c_i]) / (len(ids) - 1)
            m_ = int(np.argmax(others))
            chosen.append(m_ + 1)
            cv.append(d["pq"][m_, c_i])
        out["voting"][a] = {
            "curve": [{"m": m_ + 1, "mean_pq": round(float(mp[m_]), 4), "pooled_pq": round(float(pp[m_]), 4),
                       "tp": int(d["tp"][m_].sum()), "fp": int(d["fp"][m_].sum()), "fn": int(d["fn"][m_].sum())}
                      for m_ in range(K)],
            "best_mean_pq": {"m": best + 1, "mean_pq": round(float(mp[best]), 4),
                             "pooled_pq": round(float(pp[best]), 4), "tp": int(d["tp"][best].sum()),
                             "fp": int(d["fp"][best].sum())},
            "loo_cv_mean_pq": round(float(np.mean(cv)), 4), "loo_m_chosen": sorted(set(chosen))}
    # paired comparisons (mean PQ, the metric the project reports)
    def best_mean(d, w):
        return ((d["pq"] @ w.T) / w.sum(1)).max(0)

    comps = [("start 9B: voting(best m) - start greedy", "s9-h1c128", ("s9-h1c128", "final"))]
    comps += [(f"start 9B voting(best m) - {g} greedy", "s9-h1c128", (g, "final"))
              for g in ("g6x", "g8x", "c2x", "q3a-obj025", "q3a-obj050", "g8r", "g12")]
    comps += [("start 27B: voting(best m) - start greedy", "s27-h2c128", ("s27-h2c128", "final"))]
    comps += [(f"start 27B voting(best m) - {g} greedy", "s27-h2c128", (g, "final")) for g in ("g7", "g7r", "g9", "g7b")]
    for name, a, key in comps:
        pt = best_mean(per[a], one)[0] - gper[key]["pq"].mean()
        bt = best_mean(per[a], W) - meanpq(gper[key], W)
        out["comparisons"][name] = {"value": round(float(pt), 4), "ci95": ci(bt),
                                    "note": "best m picked on the same crops (in-sample); see loo_cv_mean_pq"}
    for a, s in (("g6x", "s9-h1c128"), ("g8x", "s9-h1c128"), ("c2x", "s9-h1c128"), ("q3a-obj025", "s9-h1c128"),
                 ("q3a-obj050", "s9-h1c128"), ("g7", "s27-h2c128")):
        pt = best_mean(per[a], one)[0] - best_mean(per[s], one)[0]
        bt = best_mean(per[a], W) - best_mean(per[s], W)
        out["comparisons"][f"{a} voting(best m) - start voting(best m)"] = {"value": round(float(pt), 4),
                                                                             "ci95": ci(bt)}
    (HERE / "sam_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", HERE / "sam_results.json", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
