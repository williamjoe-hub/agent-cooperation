"""Paired compact development and recheck on fresh layouts, no JAX."""
from pathlib import Path
import sys,os,time,json,argparse
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
V=R/'v10' if (R/'v10').is_dir() else R.parent/'lab4-v10'
sys.path[:0]=list(map(str,[D,R/'base',R/'src',V/'build']))
from submission import Agent
from responder import Responder
from core import kitchen
from dynamics import step,initial,encode,decode
from policy_lib import greedy
from arena.maps import generate
import lab10,numpy as np
import room_test
prior=Responder.policy
def roll(job):
    code,name,n,seed,modes,tag=job
    family='multiroom'
    spec=generate(family,int(code)) if int(code) else lab10.public()[9]
    k=kitchen(initial(spec,0))
    agent=Agent(R/'base')
    rules=name in ('delivery','patient','balanced')
    partner=None if rules else lab10.peer(name)
    start=time.perf_counter()
    rows={}
    for mode in modes:
        def policy(a,z,rem):
            act=room_test.handle(a,z,rem,mode,prior)
            return act
        Responder.policy=policy if mode else prior
        scores=[]; edits=[];wall=peak=0; metrics=np.zeros(9,dtype=int)
        for i in (0,1):
            seeds=[seed+int(code)*10+s for s in range(n)]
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
                    z=states[j]
                    states[j],r=step(k,states[j],*((b[j],actions[j]) if i else (actions[j],b[j])))
                    w=states[j];act=actions[j]
                    metrics[0]+=z[2:]==w[2:]
                    metrics[1]+=act<4 and k.moves[z[i]][act]//4!=z[i]//4 and z[i]//4==w[i]//4
                    metrics[2]+=min(z[4])==0
                    metrics[3]+=z==w
                    metrics[4]+=z[2+i]==3 and w[2+i]==1 and z[4]!=w[4]
                    metrics[5]+=z[3-i]==3 and w[3-i]==1 and z[4]!=w[4]
                    metrics[6]+=z[2+i]==5 and w[2+i]==9
                    metrics[7]+=z[3-i]==5 and w[3-i]==9
                    metrics[8]+=z[2+i]==1
                    delivered[j]+=r
                    obs[j]=decode(k,states[j],t+1)
            scores+=delivered
            edits.extend(getattr(s.response,'fired',0) for s in agent.sessions)
            assert all(s.response.unseen==bool(int(code)) for s in agent.sessions)
        rows[str(mode)]=dict(scores=scores,edits=edits,wall=wall,peak=peak,metrics=metrics.tolist())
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
