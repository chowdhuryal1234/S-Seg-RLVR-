import csv, json, sys
from collections import defaultdict
base='/Users/conny/Desktop/RLVR/local-notes/'
nuc=list(csv.DictReader(open(base+'outside-the-box-1126/analysis-miss-anatomy/nuclei.csv')))
types=defaultdict(lambda: defaultdict(int))
for r in nuc:
    types[r['crop']][r['type']]+=1
def fit(x,y):
    n=len(x); mx=sum(x)/n; my=sum(y)/n
    sxx=sum((a-mx)**2 for a in x); sxy=sum((a-mx)*(b-my) for a,b in zip(x,y))
    b=sxy/sxx; return b, my-b*mx, (sxy/ (sxx**.5 * sum((c-my)**2 for c in y)**.5))
for arm in ['s9-h1c128','g6x','g8x','c2x','q3a-obj025','s27-h2c128','g7']:
    rows=[json.loads(l) for l in open(base+f'paper-1119/analysis/q2a-results/{arm}/tiles.jsonl')]
    X={'all':[], 'nonsliver':[], 'interior':[]}; Y=[]
    for t in rows:
        objs=[o for o,inv in zip(t['objects'], [0]*len(t['objects']))]
        # mean over valid samples (objects==0 for invalid; approximate by excluding zeros only if invalid)
        valid=[o for o in t["objects"] if o>0] or [0]
        m=sum(valid)/len(valid)
        c=types[t['id']]
        X['all'].append(t['gt']); X['nonsliver'].append(t['gt']-c.get('sliver',0)); X['interior'].append(c.get('interior',0)); Y.append(m)
    out=[]
    for k in ['all','nonsliver','interior']:
        b,a,r=fit(X[k],Y); out.append(f"{k}: slope {b:.2f} icpt {a:.2f} r {r:.2f}")
    print(arm, ' | '.join(out))
