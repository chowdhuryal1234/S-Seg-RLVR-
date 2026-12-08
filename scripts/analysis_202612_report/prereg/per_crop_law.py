"""Per-crop break-even check on paired rollouts (seed 42: identical crop + D4 view per step index).
PQ's break-even is per crop (p* = RQ_crop/2); obj's is crop-independent (lam/(u+lam)). Prediction: PQ-GRPO (G6x)
writes fewer boxes than obj0.25 on crops where F1 is high, more where F1 is low. Crop F1 comes from a third,
independent run (obj0.5) to avoid same-sample bias. Steps 51-300. Bootstrap over groups for the top-bottom contrast."""
import json, collections, random
R = "/Users/conny/Desktop/RLVR/S-Seg-RLVR-/runs/grpo_20261020/"
def load(path, lam=None):
    g = collections.defaultdict(list)
    for line in open(R + path):
        d = json.loads(line)
        if not d["valid"]:
            continue
        O, G = d["objects"], d["gt"]; tp = 0
        if lam and O > 0:
            c = d["components"]; S = c["pq"] * (O + G) / 2
            tp = O - round((S + 8 * lam - c["obj"] * (G + 8 * lam)) / lam)
        g[(d["step"], d["id"], d["transform"])].append((O, tp, G))
    return g
pq = load("g6x-9b448c128-pq/samples.jsonl"); o25 = load("q3a-obj025-9b448c128/samples.jsonl")
o50 = load("q3a-obj050-9b448c128/samples.jsonl", 0.5)
rows = []
for k in pq:
    if 51 <= k[0] <= 300 and k in o25 and k in o50:
        f1 = sum(2 * tp / (O + G) if O + G else 0 for O, tp, G in o50[k]) / len(o50[k])
        d = sum(x[0] for x in pq[k]) / len(pq[k]) - sum(x[0] for x in o25[k]) / len(o25[k])
        rows.append((f1, d, o50[k][0][2]))
rows.sort()
q = len(rows) // 4
parts = [rows[:q], rows[q:2 * q], rows[2 * q:3 * q], rows[3 * q:]]
for i, p in enumerate(parts):
    print(f"F1 quartile {i+1}: crop F1 {sum(r[0] for r in p)/len(p):.2f}, GT {sum(r[2] for r in p)/len(p):.1f}, "
          f"PQ - obj0.25 boxes/sample {sum(r[1] for r in p)/len(p):+.2f} (n={len(p)})")
rng = random.Random(0); bs = []
for _ in range(2000):
    top = [parts[3][rng.randrange(len(parts[3]))][1] for _ in parts[3]]
    bot = [parts[0][rng.randrange(len(parts[0]))][1] for _ in parts[0]]
    bs.append(sum(top) / len(top) - sum(bot) / len(bot))
bs.sort()
print("top - bottom quartile:", round(sum(r[1] for r in parts[3]) / len(parts[3]) - sum(r[1] for r in parts[0]) / len(parts[0]), 3),
      "CI", round(bs[50], 3), round(bs[1949], 3), "(law predicts < 0)")
