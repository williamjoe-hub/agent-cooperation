"""Replay handoff cases using only team observations."""
from lab17 import *
from purge17 import Agent,Episode
from core import kitchen
from dynamics import encode,initial,decode,step
def expose(idx,n,j,mode):
    Episode.grade=mode
    data=read(D/'ablation/src-fresh.json')
    spec=data['maps'][idx]
    row=next(x for x in data['rows'] if x['map']==spec['id'] and x['role']==0 and x['partner']==n)
    a=Agent(R/'src')
    b=peer(n)
    a.reset(row['seeds0'],0);b.reset(row['seeds1'],1)
    from arena.engine import Engine
    obs=[Engine(spec).reset(row)[j]]
    old=j
    a.reset([row['seeds0'][old]],0);b.reset([row['seeds1'][old]],1)
    j=0
    k=kitchen(obs[0]);z=[encode(k,o)for o in obs]
    print(spec['id'],n,j,k.bridge,z[j][0]in k.feed)
    count=0
    for t in range(400):
        x=a.act_batch(obs);y=b.act_batch(obs)

        for l,u in enumerate(z):
            z[l],d=step(k,u,x[l],y[l])
            obs[l]=decode(k,z[l],t+1)
            if j==l:count+=d
    if mode==0:assert count==row['orders'][old]
    if mode==2:
        final=read(R/'logs/src-fresh.json')
        actual=next(v for v in final['rows']if v['map']==spec['id']and v['role']==0 and v['partner']==n)
        assert final['archive']==freeze(R/'src') and count==actual['orders'][old]
    print(mode,old,count,row['orders'][old],flush=True)
if __name__=='__main__':
    for m in (0,2):
        expose(16,'pine',0,m);expose(17,'coral',4,m);expose(17,'coral',8,m)
