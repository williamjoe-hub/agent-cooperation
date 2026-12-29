"""Paired intervals, clean map geometry and final implementation parity."""
from run import D,R,lab10,generate,kitchen,initial
from report import rows
import loading11
import json,numpy as np
from collections import defaultdict
def spec(code):
    return generate('multiroom',int(code)) if int(code) else lab10.public()[9]
def gather(tags):
    out=[]
    for tag in tags:
        for r in rows(tag):
            board=r['board']
            version='23' if tag=='final' else '17'
            m=r['rows']
            if version=='23':
                assert m['23']['scores']==m['17']['scores']
                assert m['23']['edits']==m['17']['edits']
            for x,(old,new,n) in enumerate(zip(m['0']['scores'],m[version]['scores'],m[version]['edits'])):
                out.append((tag,board,r['name'],x%r['n'],x//r['n'],old,new,n))
    return out
def summary(data):
    if not data:return None
    paired=defaultdict(list)
    for row in data:paired[row[:4]].append(row[6]-row[5])
    assert all(len(v)==2 for v in paired.values())
    vals=np.array([np.mean(v) for v in paired.values()])
    x=np.array([r[-3:] for r in data])
    rng=np.random.default_rng(7132)
    b=vals[rng.integers(0,len(vals),(10000,len(vals)))].mean(axis=1)
    delta=x[:,1]-x[:,0]
    return dict(n=len(x),orders=x[:,:2].sum(axis=0).tolist(),net=int(delta.sum()),gain=round(float(delta.mean()),4),interval=np.quantile(b,[.025,.975]).round(4).tolist(),
                won=int(sum(delta>0)),lost=int(sum(delta<0)),unchanged=int(sum(delta==0)),
                peer={u:sum(r[6]-r[5] for r in data if r[2]==u) for u in sorted(set(r[2] for r in data))})
if __name__=='__main__':
    tags=['escape','wide','bays']+(['final'] if (D/'final.json').is_file() else [])
    allrows=gather(tags)
    assert [m['id'] for m in lab10.public() if loading11.divided(kitchen(initial(m,1)))]==['known-multiroom']
    boards={r[1] for r in allrows}
    assert len({tuple(spec(code)['grid']) for code in boards})==len(boards)
    assert all(loading11.divided(kitchen(initial(spec(code),1))) for code in boards)
    data=dict(archive=lab10.freeze(R/'base'),module=lab10.sha(D/'loading11.py'),
              public=summary([r for r in allrows if r[1]=='0']),
              generated=summary([r for r in allrows if r[1]!='0']),
              recheck=summary([r for r in allrows if r[0]!='escape']),
              by_run={t:summary([r for r in allrows if r[0]==t]) for t in tags})
    print(data)
    (D/'summary.json').write_text(json.dumps(data,indent=2))
