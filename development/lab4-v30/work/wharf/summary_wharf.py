from runner import B,setup30 as s
import numpy as np
from collections import defaultdict
import sys
base=B.parent/'studies'/'chalk'/'islet'
def check(tag):
    d=base.parent/('islet+wharfTest+'+tag)
    totals=defaultdict(list)
    for f in sorted(d.glob('2-*.json')):
        ref=s.read(base/f.name)
        obs=s.read(f)
        assert ref['seeds']==obs['seeds']and all(ref['cfg'][k]==obs['cfg'][k]for k in ('peer','n','engine','map','seed'))
        a,b=(np.asarray(x['orders']).ravel()for x in (ref,obs))
        e=np.array([x['aux'].get('eligible',0) for x in obs['debug']]);done=np.array([x['aux'].get('done',0) for x in obs['debug']])
        with np.load((base/f.name).with_suffix('.npz'))as z:
            tr=z['tr'].reshape(-1,400,24)
            l=tr[:,0,0]//4%5==1
        assert (b[~l]==a[~l]).all()
        x=b-a
        if (x<0).any()and min(x)<-2 or obs['group']=='ppo' or 'full' in sys.argv:
            print(tag,obs['group'],f.stem,int(e.sum()),int(done.sum()),int(x.sum()),(a[l]).tolist(),(x[l]).tolist())
        totals[obs['group']].append(np.column_stack([a[l],b[l],x[l], e[l],done[l]]))
    for k,w in sorted(totals.items()):
        y=np.vstack(w);a,b,x,e,done=y.T
        print(tag,k,len(x),'left %.3f -> %.3f'%(a.mean(),b.mean()),'sum',int(x.sum()),'eligible',int(e.sum()),'fallback',int(done.sum()),'W/L/new0',int(sum(x>0)),int(sum(x<0)),int(sum((a>0)&(b==0))),'min',int(min(x)))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg!='full': check(arg)
