"""Compact paired trial of one event policy against local teammates."""
import sys,os, json, argparse, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from collections import Counter
HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
B=R/'v5'
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
sys.path[:0]=[str(HERE),str(B/'src'),str(R/'build/zoo6')]
import responder, hatch
from core import kitchen
from submission import Agent
from dynamics import step, initial, decode, encode
from arena.maps import generate
from neural_partner import Neural
from strangers import NoisyCook
from policy_lib import greedy
import numpy as np
base=responder.provision
SPECS=json.loads((R/'public-maps.json').read_bytes())

def model(name):
    if name=='neural':return Neural(B)
    if name=='noisy':return NoisyCook()
    if name in ('balanced','delivery','patient'):return None
    from partner6 import Partner
    return Partner(name)

def trial(job):
    idx,spec,style,modes,n,offset,trace=job
    model2=model(style)
    agent=Agent(B/'src')
    out={}
    for mode in modes:
        if mode=='v5':responder.provision=base
        else:
            import assist
            responder.provision=lambda actor,z:assist.try_policy(actor,z,mode)
        rows=[]
        for j in range(n):
            role=j%2;seed=offset+idx*1000+j
            obs=initial(spec,seed)
            if (j//2)%2:obs['players'].reverse()
            k=kitchen(obs);z=encode(k,obs)
            agent.reset([seed+100],role)
            if model2:model2.reset([seed+200],1-role)
            else:rng=np.random.default_rng(seed+200)
            stats=Counter(); events=[];end=[];before=None
            for t in range(400):
                a=agent.act_batch([obs])[0]
                b=model2.act_batch([obs])[0] if model2 else greedy(obs,1-role,rng,style)
                u,r=step(k,z,*((b,a) if role else (a,b)))
                ep=agent.sessions[0]
                alt=ep.response.generic
                if ep.active:stats['initial']+=1
                elif ep.response.special:
                    stats['special']+=1
                    if alt.error>.315:stats['uncertain']+=1
                    if alt.mode>=6:stats['static' if alt.mode==6 else 'wander' if alt.mode==7 else 'predictable']+=1
                if getattr(ep.response,'custom',False):stats['custom']+=1
                if r:end.extend([t]*r)
                for p,label in [(role,'me'),(1-role,'them')]:
                    if z[p+2]==3 and u[p+2]==1:stats[label+'put']+=1
                    if z[p+2]==5 and u[p+2]==9:stats[label+'serve']+=1
                if a<4 and k.moves[z[role]][a]//4!=u[role]//4:stats['collisions']+=1
                if z[:2]==u[:2] and z[2:4]==u[2:4]:stats['idle']+=1
                if trace:events.append([t,*z,a,b,round(alt.error,2),alt.mode,ep.response.special])
                z=u;obs=decode(k,z,t+1)
            rows.append(dict(seed=seed,role=role,orders=len(end),times=end,metrics=stats,trace=events))
        out[mode]=rows
    print(spec["id"],style,[round(mean(r['orders'] for r in out[m]),3) for m in modes],flush=True)
    return dict(spec=spec,style=style,results=out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--maps',nargs='+',default="0 1 3 4 5 6 7 9".split())
    ap.add_argument('--gen',type=int,nargs='*',default=[])
    ap.add_argument('--modes',nargs='+',default=['v5'])
    ap.add_argument('--offset',type=int,default=225600)
    ap.add_argument('--n',type=int,default=6)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--style',nargs='+',default=['neural'])
    ap.add_argument('--name',default='base')
    ap.add_argument('--trace',action='store_true')
    a=ap.parse_args()
    maps=[(int(s),SPECS[int(s)]) for s in a.maps if s.isdigit()]
    maps.extend((20+j,generate(f,s)) for f in a.maps if not f.isdigit() for j,s in enumerate(a.gen))
    start=time.perf_counter()
    tasks=[(i,s,p,a.modes,a.n,a.offset,a.trace)for i,s in maps for p in a.style]
    with ProcessPoolExecutor(a.workers) as pool:res=list(pool.map(trial,tasks))
    for sty in a.style:
        for m in a.modes:
            rows=[r for task in res if task['style']==sty for r in task['results'][m]]
            print(sty,m,len(rows),round(mean(x['orders'] for x in rows),4),sum(x['orders']==0 for x in rows))
    (HERE/(a.name+'.json')).write_text(json.dumps(dict(config=vars(a),results=res,seconds=time.perf_counter()-start),separators=(',',':')))
if __name__=='__main__':main()
