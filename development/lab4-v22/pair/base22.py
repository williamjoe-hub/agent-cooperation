from cases22 import *
import pair22
import compose19
from concurrent.futures import ProcessPoolExecutor
def run(task):
    family,seed,m=task
    layout=generate(family,seed)
    obs=[initial(layout,seed+1000+j) for j in range(m)]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    class Measured(compose19.Team):
        def pair(self,obs):
            self.last=super().pair(obs)
            return self.last
    submission.Team=Measured
    agent=submission.Agent(S)
    agent.reset(list(range(seed+1000,seed+1000+m)),0)
    z=[encode(k,o) for o in obs]
    old=[];ts=[];counts=[0]*m
    for t in range(400):
        if t==(1 if k.bridge else 23):
            old=[counts[j]+realized(k,z[j],e.team.actions[t:],400-t,e.option)for j,e in enumerate(agent.sessions)]
        st=time.perf_counter()
        agent.act_batch(obs)
        ts.append(time.perf_counter()-st)
        for j,e in enumerate(agent.sessions):
            assert e.active and not e.plan
            zz,d=step(k,z[j],*e.team.last)
            assert zz==e.expected
            counts[j]+=d
            z[j]=zz
            obs[j]=decode(k,z[j],t+1)
    out=dict(family=family,seed=seed,old=old,new=counts,ts=ts)
    print(family,seed,sum(old),sum(counts),min(y-x for x,y in zip(old,counts)),round(sum(ts),2),round(max(ts),2),ts.index(max(ts)),flush=True)
    (D/'cache'/('v19-'+str(seed)+'-'+family+'.json')).write_text(json.dumps(out))
if __name__=='__main__':
    jobs=[(f,3174280+j,16) for j in range(4) for f in ('handoff','multiroom','bottleneck','ring','open')]
    with ProcessPoolExecutor(3)as ex:list(ex.map(run,jobs))

