"""Conservative grouping. Both roles and different peers share a map seed."""
import json,numpy as np
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
rng=np.random.default_rng(378110)
def counts(values):
    g=defaultdict(list)
    for m,a,b,seed,mode in values:
        g[m,seed].append(b-a)
    groups=[s for s in g.values()]
    assert len(set(map(len,groups)))==1
    dx=np.array([b-a for m,a,b,s,mode in values])
    lo,hi=np.quantile(rng.choice(np.mean(groups,axis=1),(6000,len(groups))).mean(1),[.025,.975])
    return dict(n=len(dx),v9r=sum(x[1]for x in values),candidate=sum(x[2]for x in values),effect=round(float(dx.mean()),4),
                zeros=[sum(x[i]==0 for x in values) for i in (1,2)],wtl=[int((dx>0).sum()),int((dx==0).sum()),int((dx<0).sum())],
                intervened=sum(x[4]>0 for x in values),clusters=len(groups),interval=[round(float(v),4) for v in (lo,hi)])
def make(tag):
    result=json.loads((D/(tag+'.json')).read_bytes())
    sets=defaultdict(list)
    assert result['config']['modes']==[0,12]
    for r in result['rows']:
        name=r['partner'];m=r['layout']
        for a,b in zip(*[t['games'] for t in r['results']],strict=True):
            assert a['seed']==b['seed'] and a['role']==b['role']
            for k in (m,name,'role'+str(a['role']),'all'):
                sets[k].append((m,a['score'],b['score'],a['seed'],b['extra']))
    out={key:counts(items) for key,items in sorted(sets.items())}
    print(tag,out['all'])
    return out
if __name__=='__main__':
    data={t:make(t) for t in ('weak','normal','fresh','mild','last','gaps') if (D/(t+'.json')).is_file()}
    (D/'results.json').write_text(json.dumps(data,indent=2),encoding='utf8')


