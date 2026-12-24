"""Compare the stove-reservation intervention with the unchanged candidate."""
from lab16 import *
from core import kitchen
from submission import Agent
from dynamics import initial,encode,step,decode
import ring16,switch16
def run(job):
    who,role=job
    spec=public()[1]
    n=24
    seeds=[321461+1277*i for i in range(n)]
    k=kitchen(initial(spec,0))
    records=[]
    saved=switch16.choose
    for m in [0,11]:
        if m:ring16.enable(m)
        a=Agent(R/'src')
        a.reset([s+role+1 for s in seeds],role)
        b=peer(who)
        b.reset([s+2-role for s in seeds],1-role)
        obs=[initial(spec,s)for s in seeds]
        for x in obs[1::2]:x['players'].reverse()
        z=[encode(k,x)for x in obs];counts=[0]*n
        for t in range(400):
            u,v=a.act_batch(obs),b.act_batch(obs)
            if role:u,v=v,u
            for j,state in enumerate(z):
                z[j],r=step(k,state,u[j],v[j]);counts[j]+=r
                obs[j]=decode(k,z[j],t+1)
        records.append(counts)
    switch16.choose=saved
    return records
if __name__=='__main__':
    names=['oak','mango','rose','azure','sienna','spark','neural','steel','peach','drift','pilot','sous']
    jobs=[(who,i)for who in names for i in range(2)]
    with ProcessPoolExecutor(16)as pool:raw=list(pool.map(run,jobs))
    out=np.array(raw).reshape(len(names),2,2,24)
    save(D/'ring_general.json',dict(names=names,counts=raw,archive=freeze(R/'src')))
    print(names,out.sum((1,3)),out.sum((0,1,3)),(out==0).sum((0,1,3)))
