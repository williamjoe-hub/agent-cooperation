"""Replay handoff cases using only team observations."""
from lab17 import *
# Reconstruct the pre-recovery decision rule using the same actor checkpoints.
# The two late corrections are added in choose(), after act() returns.
import play17
play17.choose=play17.act
from submission import Agent
from core import kitchen
from dynamics import encode,initial,decode,step
def expose(idx,n,j):
    data=read(D/'ablation/src-fresh.json')
    spec=data['maps'][idx]
    row=next(x for x in data['rows'] if x['map']==spec['id'] and x['role']==0 and x['partner']==n)
    a=Agent(R/'src')
    b=peer(n)
    a.reset(row['seeds0'],0);b.reset(row['seeds1'],1)
    from arena.engine import Engine
    obs=Engine(spec).reset(row)
    k=kitchen(obs[0]);z=[encode(k,o)for o in obs]
    print(spec['id'],n,j,k.bridge,z[j][0]in k.feed)
    count=0
    for t in range(400):
        x=a.act_batch(obs);y=b.act_batch(obs)
        if t%35==10:print(t,z[j],x[j],y[j])
        for l,u in enumerate(z):
            z[l],d=step(k,u,x[l],y[l])
            obs[l]=decode(k,z[l],t+1)
            if j==l:count+=d
    assert count==row["orders"][j]
    print(count,row['orders'][j])
if __name__=='__main__':
    expose(16,'pine',0);expose(17,'coral',4)
