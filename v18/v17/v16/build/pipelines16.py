from lab16 import *
from core import kitchen
from dynamics import initial,decode,step,encode
from submission import Agent
from transfer8 import realized
from flow16 import propose
def test(seed):
    spec=generate('handoff',seed)
    k=kitchen(initial(spec,1))
    a=Agent(R/'base');a.reset(list(range(16)),0)
    obs=[initial(spec,4356+j)for j in range(16)]
    for o in obs[1::2]:o['players'].reverse()
    for t in range(2):
        a.act_batch(obs)
        obs=[decode(k,e.expected,t+1)for e in a.sessions]
    times=[];rows=[]
    for style in (1,2):
        start=time.perf_counter();result=[]
        for e in a.sessions:
            z=e.expected;old=e.team.actions[2:];i=int(z[1] in k.feed)
            q=propose(k,z,398,style) if z[2+i] in (1,3) and z[3-i]==1 and z[4:]==((23,23),()) else old
            result.append([realized(k,z,x,398,e.option)for x in (old,q)])
        times.append(time.perf_counter()-start);rows.append(result)
    x=np.array(rows)
    print(seed,[round(t,2)for t in times],np.maximum(x[:,:,1]-x[:,:,0],0).sum(1),flush=True)
    return dict(seed=seed,times=times,orders=rows)
if __name__=='__main__':
    with ProcessPoolExecutor(6)as p:rows=list(p.map(test,range(483821,483847)))
    save(D/'pipeline.json',rows)
