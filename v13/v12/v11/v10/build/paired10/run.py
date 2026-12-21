"""Paired compact development and recheck on fresh layouts, no JAX."""
from pathlib import Path
import sys,os,time,json,argparse
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
V=R/'v9' if (R/'v9').is_dir() else R.parent/'lab4-v9'
sys.path[:0]=list(map(str,[D,R/'base',R/'src',V/'build',V/'build/extra9']))
from submission import Agent
from responder import Responder
from core import kitchen
from dynamics import step,initial,encode,decode
from policy_lib import greedy
from arena.maps import generate
import lab9,labextra,numpy as np
import pass10
prior=Responder.policy
def roll(job):
    code,name,n,seed,modes,tag=job
    family='multiroom' if code[0]=='m' else 'bottleneck'
    spec=generate(family,int(code[1:]))
    k=kitchen(initial(spec,0))
    agent=Agent(R/'base')
    rules=name in ('delivery','patient','balanced')
    partner=None if rules else (labextra if name in labextra.NAMES else lab9).peer(name)
    start=time.perf_counter()
    rows={}
    for mode in modes:
        def policy(a,z,rem):
            u=prior(a,z,rem)
            if not a.unseen:return u
            if mode==20:
                from shortcut10 import adjust
                v=adjust(a,z,rem,u)
                if v!=u:a.fired=getattr(a,'fired',0)+1
                return v
            v=pass10.propose(a,z,rem,u,mode)
            if v is not None and v!=u:
                a.fired=getattr(a,'fired',0)+1
                a.last=a.generic.last=v
                a.generic.plan.clear();a.generic.solo.clear()
                a.reference.prev=None;a.reference.plan.clear()
                a.bridge.clear()
                return v
            return u
        Responder.policy=policy if mode else prior
        scores=[]; edits=[];wall=peak=0
        for i in (0,1):
            seeds=[seed+int(code[1:])*10+s for s in range(n)]
            agent.reset([s+101+i for s in seeds],i)
            if rules:rngs=[np.random.default_rng(s+102-i) for s in seeds]
            else:partner.reset([s+102-i for s in seeds],1-i)
            obs=[initial(spec,s) for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            states=[encode(k,o) for o in obs]
            delivered=[0]*n
            for t in range(400):
                t0=time.perf_counter();actions=agent.act_batch(obs)
                dt=time.perf_counter()-t0;wall+=dt;peak=max(dt,peak)
                b=[greedy(o,1-i,g,name) for o,g in zip(obs,rngs)] if rules else partner.act_batch(obs)
                for j in range(n):
                    states[j],r=step(k,states[j],*((b[j],actions[j]) if i else (actions[j],b[j])))
                    delivered[j]+=r
                    obs[j]=decode(k,states[j],t+1)
            scores+=delivered
            edits.extend(getattr(s.response,'fired',0) for s in agent.sessions)
            assert all(s.response.unseen for s in agent.sessions)
        rows[str(mode)]=dict(scores=scores,edits=edits,wall=wall,peak=peak)
        print(f"{code} {name:8} {mode:2} {sum(scores):3} {sum(scores)-sum(rows[str(modes[0])]['scores']):+3} {sum(edits):4} {wall:4.1f} {time.perf_counter()-start:4.1f}",flush=True)
    result=dict(board=code,name=name,n=n,seed=seed,rows=rows)
    with open(D/(tag+'.jsonl'),'a') as s:s.write(json.dumps(result)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--boards',nargs='+',required=True)
    p.add_argument('--users',nargs='+',default=['cargo','coop','drift','delivery'])
    p.add_argument('--n',type=int,default=1)
    p.add_argument('--seed',type=int,default=141530101)
    p.add_argument('--modes',type=int,nargs='+',default=[0,1,2,3])
    q=p.parse_args()
    jobs=[(b,u,q.n,q.seed,q.modes,q.tag) for b in q.boards for u in q.users]
    (D/(q.tag+'.jsonl')).write_text('')
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(roll,jobs))
    (D/(q.tag+'.json')).write_text(json.dumps(dict(config=vars(q),rows=rows)))
