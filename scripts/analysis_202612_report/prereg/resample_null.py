"""Beta-binomial resampling null for 'lost' (hit 1-3/16 at start, 0/16 after) and 'gained' (0/16 -> >=1/16) nuclei
if the SAME start policy were simply re-sampled 16 more times. Fitted separately to slivers and non-slivers."""
import json, math
T = "/Users/conny/Desktop/RLVR/local-notes/paper-1119/analysis/q2a-results/s9-h1c128/tiles.jsonl"
def lbeta(a, b): return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
n = 16
for label in ["non-sliver", "sliver"]:
    hits = []
    for line in open(T):
        d = json.loads(line); sl = set(d["slivers"])
        hits += [k for g, k in zip(d["gids"], d["hit_counts"]) if (g in sl) == (label == "sliver")]
    ll = lambda a, b: sum(lbeta(k + a, n - k + b) - lbeta(a, b) for k in hits)
    _, a, b = max((ll(a, b), a, b) for a in [0.02 * i for i in range(1, 150)] for b in [0.02 * i for i in range(1, 150)])
    lost = sum(math.exp(lbeta(a + k, b + 32 - k) - lbeta(a + k, b + 16 - k)) for k in hits if 1 <= k <= 3)
    gain = sum(1 - math.exp(lbeta(a, b + 32) - lbeta(a, b + 16)) for k in hits if k == 0)
    print(label, "n", len(hits), "a,b", round(a, 2), round(b, 2), "| hit 1-3:", sum(1 <= k <= 3 for k in hits),
          "null lost", round(lost, 1), "| hit 0:", hits.count(0), "null gained", round(gain, 1))
