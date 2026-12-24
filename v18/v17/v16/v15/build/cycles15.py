from lab15 import *
import branch15 as b
from submission import Agent,Episode
from core import kitchen
from dynamics import initial,encode,decode,step
from transfer8 import realized
def test(job):
 f,seed=job;spec=generate(f,seed)
 agent=Agent(R/'base');agent.reset(list(range(16)),0)
 obs=[initial(spec,999+j)for j in range(16)]
 k=kitchen(obs[0]);z=[encode(k,o)for o in obs]
 for t in range(17):
    a=agent.act_batch(obs)
    for j,e in enumerate(agent.sessions):
        z[j]=e.expected
        obs[j]=decode(k,z[j],t+1)
 start=time.perf_counter();results=[];cpu=time.process_time()
 for j,e in enumerate(agent.sessions):
    old=e.team.actions[17:]
    cand=b.upgrade(k,z[j],383,e.option,old) if b.eligible(k) else old
    results.append([realized(k,z[j],path,383,e.option)for path in (old,cand)])
 d=dict(f=f,seed=seed,results=results,sec=time.perf_counter()-start,cpu=time.process_time()-cpu)
 print(f,seed,np.array(results).sum(0),round(d['sec'],2),round(d['cpu'],2),flush=True)
 return d
if __name__=='__main__':
 jobs=[(f,s)for s in range(48651,48657) for f in ('ring','bottleneck','multiroom','open')]
 with ProcessPoolExecutor(5) as pool:rows=list(pool.map(test,jobs))
 save(D/'cycles.json',rows)

