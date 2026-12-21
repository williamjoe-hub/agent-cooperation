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
import chef10,universal9
prior=universal9.response
def roll(job):
    code,name,n,seed,modes,tag=job
    family='handoff'
    spec=generate(family,int(code[1:]))
    k=kitchen(initial(spec,0))
    agent=Agent(R/'base')
    rules=name in ('delivery','patient','balanced')
    partner=None if rules else (labextra if name in labextra.NAMES else lab9).peer(name)
    start=time.perf_counter()
    rows={}
    for mode in modes:
        def policy(ep,z,rem):
            if mode==11:
                from stall10 import choose
                v=choose(ep,z,rem)
            else:
                v=chef10.choose(ep,z,rem,mode)
            if v is not None:
                ep.response.fired=getattr(ep.response,'fired',0)+1
                return v
            return prior(ep,z,rem)
        universal9.response=policy if mode else prior
        lost=np.zeros(5,dtype=int)
        scores=[]; edits=[];wall=peak=0
        for i in (0,1):
            seeds=[seed+int(code[1:])*10+s for s in range(n)]
            agent.reset([s+101+i for s in seeds],i)
            if rules:rngs=[np.random.default_rng(s+102-i) for s in seeds]
            else:partner.reset([s+102-i for s in seeds],1-i)
            obs=[initial(spec,s) for s in seeds]
            for o in obs:
                if i==0:o['players'].reverse()
            states=[encode(k,o) for o in obs]
            assert all(z[i] not in k.feed and z[1-i] in k.feed for z in states)
            delivered=[0]*n
            for t in range(400):
                t0=time.perf_counter();actions=agent.act_batch(obs)
                dt=time.perf_counter()-t0;wall+=dt;peak=max(dt,peak)
                b=[greedy(o,1-i,g,name) for o,g in zip(obs,rngs)] if rules else partner.act_batch(obs)
                for j in range(n):
                    z=states[j];ts=z[4];held=z[i+2]
                    ready=min(ts)==0
                    loose=any(h==5 and c in k.bridge for c,h in z[5])
                    lost[0]+=ready;lost[1]+=ready and held!=5 and not loose
                    lost[2]+=ready and loose;lost[3]+=ts==(21,21);lost[4]+=held==1 and any(c in k.bridge for c,h in z[5])
                    states[j],r=step(k,states[j],*((b[j],actions[j]) if i else (actions[j],b[j])))
                    delivered[j]+=r
                    obs[j]=decode(k,states[j],t+1)
            scores+=delivered
            edits.extend(getattr(s.response,'fired',0) for s in agent.sessions)
            assert all(s.response.unseen for s in agent.sessions)
        rows[str(mode)]=dict(scores=scores,edits=edits,wall=wall,peak=peak,lost=lost.tolist())
        print(f"{code} {name:8} {mode:2} {sum(scores):3} {sum(scores)-sum(rows[str(modes[0])]['scores']):+3} {sum(edits):4} {wall:4.1f} {time.perf_counter()-start:4.1f}",flush=True)
    result=dict(board=code,name=name,n=n,seed=seed,rows=rows)
    with open(D/(tag+'.jsonl'),'a') as s:s.write(json.dumps(result)+'\n')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--boards',nargs='+',required=True)
    p.add_argument('--users',nargs='+',default=['cargo','coop','drift'])
    p.add_argument('--n',type=int,default=1)
    p.add_argument('--seed',type=int,default=141530101)
    p.add_argument('--modes',type=int,nargs='+',default=[0,1,2,3])
    q=p.parse_args()
    jobs=[(b,u,q.n,q.seed,q.modes,q.tag) for b in q.boards for u in q.users]
    (D/(q.tag+'.jsonl')).write_text('')
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(roll,jobs))
    (D/(q.tag+'.json')).write_text(json.dumps(dict(config=vars(q),rows=rows)))

