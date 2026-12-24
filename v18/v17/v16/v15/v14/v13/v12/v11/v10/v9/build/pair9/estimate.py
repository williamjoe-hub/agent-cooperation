"""Report paired validation performance with an exploratory grouped interval.
The same map and teammate are measured with both versions. A bootstrap unit
includes every seed and both roles for one map and partner.
"""
from summary import D, gather, summarize
import numpy as np
import json
from collections import defaultdict

def assessment(rows):
    grouped=defaultdict(list)
    for idx, user, role, ref, alt, ticks, peak, elapsed in rows:
        grouped[idx,user].append(alt-ref)
    rng=np.random.default_rng(90405)
    total=np.array([[sum(v),len(v)] for v in grouped.values()])
    batch=total[rng.integers(0,len(total),(10000,len(total)))].sum(axis=1)
    intervals=np.quantile(batch[:,0]/batch[:,1],[.025,.975])
    a=np.array([r[3:] for r in rows])
    delta=a[:,1]-a[:,0]
    scores={name:round(float(np.mean(v)),4) for name,v in [('base',a[:,0]),('new',a[:,1]),('delta',delta)]}
    return dict(n=len(rows),groups=len(total),**scores,exploratory_ci=intervals.round(4).tolist(),
                won=int(sum(delta>0)),tied=int(sum(delta==0)),lost=int(sum(delta<0)),
                by_partner={name:int(sum(r[4]-r[3] for r in rows if r[1]==name)) for name in sorted(set(r[1] for r in rows))},
                peak_batch_s=round(float(a[:,3].max()),4))

if __name__=='__main__':
    review=gather('review',90)
    rows={'calibrate':gather('calibrate',10),
          'public_review':[x for x in review if x[0]<10],
          'generated_review':[x for x in review if x[0]>=925500]}
    if (D/'gate.json').exists():
        for r in json.loads((D/'gate.json').read_text())['rows']:
            versions=r['rows']
            ref=versions['90' if r['idx']<10 else '0']
            assert versions['91']['scores']==ref['scores']
            assert versions['91']['count']==ref['count']
    result={name:assessment(r) for name,r in rows.items() if r}
    contents=json.dumps(result,indent=2)
    (D/'estimates.json').write_text(contents)
    print(contents)
