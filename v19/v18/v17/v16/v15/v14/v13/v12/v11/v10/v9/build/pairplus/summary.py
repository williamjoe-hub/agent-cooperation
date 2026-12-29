"""Paired aggregate by partner with matched roles and starts."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
D=Path(__file__).resolve().parent
def rows(tag):
    p=D/(tag+'.json')
    raw=json.loads(p.read_bytes())
    assert raw['config']['modes']==[0,20]
    out=[]
    for r in raw['rows']:
        n=r['n']
        for j,(s,t) in enumerate(zip(r['rows']['0']['scores'],r['rows']['20']['scores'])):
            out.append((r['idx'],r['user'],r['seed']+j%n,j//n,s,t))
    return out
def aggregate(rr):
    groups=defaultdict(list)
    for i,name,seed,role,s,t in rr:groups[i,name,seed].append(t-s)
    assert all(len(v)==2 for v in groups.values())
    a=np.array([r[-2:] for r in rr]);d=a[:,1]-a[:,0]
    draws=np.array([np.mean(v) for v in groups.values()])
    rng=np.random.default_rng(612515)
    ci=np.quantile(draws[rng.integers(0,len(draws),(10000,len(draws)))].mean(axis=1),[.025,.975])
    return dict(pairs=len(d),orders=a.sum(axis=0).tolist(),gain=int(d.sum()),mean=float(d.mean()),exploratory_ci=ci.round(4).tolist(),won=int(sum(d>0)),tied=int(sum(d==0)),lost=int(sum(d<0)),
                net_by_peer={p:sum(r[-1]-r[-2] for r in rr if r[1]==p) for p in sorted(set(r[1] for r in rr))},
                net_by_layout={i:sum(r[-1]-r[-2] for r in rr if r[0]==i) for i in (4,6)})
if __name__=='__main__':
    r={k:rows(k) for k in ('cross','confirm')}
    r['joint']=r['cross']+r['confirm']
    out=json.dumps({k:aggregate(v) for k,v in r.items()},indent=2)
    (D/'summary.json').write_text(out,encoding='utf8')
    print(out)
