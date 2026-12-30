"""Small matched-check summary for the selected combination."""
import json,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
file=here/'quay30.py'
def runs():
    for pool in ('dev','isledev','seaside'):
        for f in sorted((here/'mingle').glob(pool+'_*_0.npz')):
            n=int(f.stem.split('_')[1]);rows=[]
            for role,want in enumerate(((67113472,1,0,400),(4,.5,0,400))):
                with np.load(f.with_name(f'{pool}_{n}_{role}.npz'))as d:
                    values=d['variants'];out=d['results']
                    row=np.flatnonzero((values==want).all(axis=1))[0]
                    rows.extend(list(zip(out[0,:,0],out[row,:,0])))
            yield pool,n,np.array(rows,int)
data=list(runs())
for pool in ('dev','isledev','seaside','all'):
    entries=[r for p,_,r in data if p==pool or pool=='all']
    a,b=np.concatenate(entries).T
    diff=np.array([(s[:,1]-s[:,0]).sum()for s in entries])
    print(pool,len(entries),len(a),a.sum(),b.sum(),(b-a).sum(),(a==0).sum(),(b==0).sum(),'W/L',(diff>0).sum(),(diff<0).sum())
ref=json.loads((here/'python-ppo.json').read_bytes())
h=hashlib.sha256(file.read_bytes()).hexdigest()
allorig=[];allafter=[]
for v in ref.values():
    assert v['code']==h
    delta=sum(v['after'])-sum(v['before'])
    s=next(s for p,r,s in data if p=='dev' and r==v['r'])
    allorig.extend(v['before']);allafter.extend(v['after'])
    print('r',v['r'],'base',sum(v['before']),'base C++',s[:,0].sum(),'gain',delta,'gain C++',(s[:,1]-s[:,0]).sum())
a,b=np.array([allorig,allafter]);print('Python',len(a),a.sum(),b.sum(),b.sum()-a.sum(),(a==0).sum(),(b==0).sum(),(b-a).reshape(-1,2,4).sum(axis=(0,2)))

