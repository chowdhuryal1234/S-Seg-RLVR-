"""Paired training-rollout comparison of reward arms that share a seed (same crop + D4 view at every step index).
TP/FP per obj sample are backed out of the logged pq and obj components: sum IoU = pq*(objects+gt)/2,
FP = (sumIoU + 8*lam - obj*(gt + 8*lam)) / lam (exact for ~99% of samples). CPU only, read-only inputs."""
import json, collections, random
R = "/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/"
def load(path, lam=None):
    g = collections.defaultdict(list)
    for line in open(R + path):
        d = json.loads(line)
        if d.get("gt_member"):
            continue
        O = d["objects"] if d["valid"] else 0
        tp = fp = 0
        if lam and d["valid"] and O > 0:
            c, G = d["components"], d["gt"]
            S = c["pq"] * (O + G) / 2
            fp = round((S + 8 * lam - c["obj"] * (G + 8 * lam)) / lam); tp = O - fp
        g[(d["step"], d["id"], d["transform"])].append((O, tp, fp, d["valid"]))
    return g
def paired(a, b, field=0, lo=51, hi=300, B=2000):
    diffs = []
    for k in a:
        if k in b and lo <= k[0] <= hi:
            va = [x[field] for x in a[k] if x[3]]; vb = [x[field] for x in b[k] if x[3]]
            if va and vb:
                diffs.append(sum(vb) / len(vb) - sum(va) / len(va))
    m = sum(diffs) / len(diffs); rng = random.Random(0)
    bs = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(B))
    return len(diffs), round(m, 3), round(bs[int(.025 * B)], 3), round(bs[int(.975 * B)], 3)
g = "grpo_20261020/"; t = "trustmix_20261104/"
o25 = load(g + "q3a-obj025-9b448c128/samples.jsonl", 0.25); o50 = load(g + "q3a-obj050-9b448c128/samples.jsonl", 0.5)
for f, n in [(0, "boxes"), (1, "TP"), (2, "FP")]:
    print("9B obj0.5 - obj0.25", n, paired(o25, o50, f))
pq = load(g + "g6x-9b448c128-pq/samples.jsonl")
print("9B obj0.25 - PQ(G6x) boxes", paired(pq, o25))
print("9B PQ+count(G8x) - PQ(G6x) boxes", paired(pq, load(g + "g8x-9b448c128-pqcount/samples.jsonl")))
print("27B wPQ0.3/0.7(G5) - PQ(G2) boxes", paired(load(t + "g2-27b448-trustmix-pq-from-s2c256/samples.jsonl"),
                                                 load(t + "g5-27b448-trustmix-wpq-fp03-fn07-from-s2c256/samples.jsonl")))
