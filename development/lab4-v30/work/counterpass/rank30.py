"""Paired forecast, grouped by held-out development map, not training data."""
from pathlib import Path
import numpy as np
from collections import defaultdict as dd
HERE=Path(__file__).resolve().parent
POOLS=('dev','isledev','seaside')
def results(root='atoms',role=1):
    by=dd(dict)
    for q in POOLS:
        for f in sorted((HERE/root).glob(f'{q}_*_{role}.npz'),key=lambda f:int(f.stem.split('_')[1])):
            rec=np.load(f);v=rec['variants'];r=rec['results'];b=r[0].astype(int)
            assert not v[0,0] and (b[:,2]>=0).all()
            for i,key in enumerate(v):
                by[tuple(key)][(q,int(f.stem.split('_')[1]))]=(r[i].astype(int),b,rec['ids'][:,0],rec['tick'])
            rec.close()
    return by
def review(root='atoms',role=1,n=20,verbose=False,include=None,bysets=False,sub=None):
    by=results(root,role)
    if not by:print('no data');return
    cover=max(len(u)for u in by.values())
    scores=[]
    for option,items in by.items():
        if len(items)<cover:continue
        bit,factor,delay,end=option;bit=int(bit)
        if include and bit not in include:continue
        total=0;roles=[0,0];groups=[0,0,0]
        nup=ndown=w=l=k=zero=0;bad=0;mapd=[]
        for (pool,r),(a,b,i,t) in items.items():
            eligible=np.ones(len(i),bool) if sub is None else sub(i,t,a,b,pool,r)
            a=a[eligible];b=b[eligible];i=i[eligible]
            x=a[:,0]-b[:,0]
            k+=len(x)
            d=int(x.sum());total+=d;mapd.append(d);w+=int(d>0);l+=int(d<0)
            nup+=int((x>0).sum());ndown+=int((x<0).sum())
            zero+=int((a[:,0]==0).sum()-(b[:,0]==0).sum())
            bad+=int((a[:,4]-b[:,4]).sum())
            for u in (0,1):roles[u]+=int(x[i==u].sum())
            groups[POOLS.index(pool)]+=d
        low=total-max(mapd)
        opt=str(bit)if factor==1 and delay==0 and end==400 else f'{bit}@{factor:g}/{int(delay)}-{int(end)}'
        scores.append((total,opt,groups,roles,w,l,nup,ndown,zero,bad,low,mapd))
    print(root,'side',role,'n',k,'maps',cover,'delta code sets roles map W/L games W/L zero jam residual')
    for row in sorted(scores,key=(lambda x:x[0])if not bysets else (lambda x:min(x[2])*.8+x[0]),reverse=True)[:n]:
        print(*row[:11],row[-1] if verbose else '')
if __name__=='__main__':
    import sys
    for role in (1,0):review(sys.argv[1],role,int(sys.argv[2])if len(sys.argv)>2 else 14)

