"""Summarize a candidate relative to mode 0, matching seed, player, board and peer."""
import json,sys
from pathlib import Path
import numpy as np

def comparison(src,mode):
    rows=json.loads(Path(src).read_text())['rows']
    base={(r['idx'],r['seed'],r['role'],r['name'],r['side']):r for r in rows if not r['mode']}
    candidate={(r['idx'],r['seed'],r['role'],r['name'],r['side']):r for r in rows if r['mode']==mode}
    assert set(base)==set(candidate)
    obs=[]
    for key in sorted(base):
        a=base[key]
        b=candidate[key]
        assert len(a['orders'])==len(b['orders'])
        for t,(x,y) in enumerate(zip(a['orders'],b['orders'])):
            obs.append((key[0],key[1]+t,key[2],key[3],key[4],x,y))
    def stats(rows):
        if not rows:return None
        x,y=np.array([r[5:] for r in rows]).T
        diff=y-x
        return dict(n=len(rows),mean=[round(float(x.mean()),5),round(float(y.mean()),5)],gain=round(float(diff.mean()),5),net=int(diff.sum()),zeros=[int((x==0).sum()),int((y==0).sum())],win=int((diff>0).sum()),loss=int((diff<0).sum()))
    report=dict(total=stats(obs),by_name={},by_side={},by_board={})
    for col,tag in [(0,'by_board'),(3,'by_name'),(4,'by_side')]:
        for name in sorted(set(row[col] for row in obs)):
            report[tag][name]=stats([r for r in obs if r[col]==name])
    return report

if __name__=='__main__':
    src=sys.argv[1];mode=int(sys.argv[2])
    print(json.dumps(comparison(src,mode),indent=2))

