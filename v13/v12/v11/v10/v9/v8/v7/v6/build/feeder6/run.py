"""Paired screenings on the feeding side. Run in the reproduction root."""
from pathlib import Path
import os, sys, json, argparse, time, hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[n]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'v5' if (ROOT/'v5/src/hatch.py').is_file() else ROOT
sys.path.insert(0,str(BASE/'src'))
from dynamics import initial,encode,decode,step
from core import kitchen
from submission import Agent
from neural_partner import Neural
from strangers import NoisyCook
from arena.maps import generate
from policy_lib import greedy
import numpy as np
import responder, hatch
import feed
sys.path.insert(1,str(ROOT/'build/zoo6'))
from partner6 import Partner
@lru_cache(None)
def agents():
    return Agent(BASE/'src'),Neural(BASE),NoisyCook()
def evaluate(task):
    seed,offset,n,modes,other,full,trace=task
    policy,neural,noisy=agents()
    spec=json.loads((BASE/'public-maps.json').read_bytes())[seed] if seed in (2,8) else generate('handoff',seed)
    rows=[]
    for name in modes:
        feed.setup(name)
        prov=hatch.provision if name=='base' else feed.provision
        responder.provision=prov
        for j in range(n):
            x=offset+64*seed+j
            obs=initial(spec,x); k=kitchen(obs)
            if j%2: obs['players'].reverse()
            z=encode(k,obs)
            role=int(z[0] not in k.feed)
            assert z[role] in k.feed
            policy.reset([x+199],role)
            rng=np.random.default_rng(x+800)
            if other in ('neural','noisy','temp','rush','team'):
                who=Partner(other) if other in ('rush','team') else noisy if other=='noisy' else neural if other=='neural' else Neural(BASE,1.25,.08)
                who.reset([x+800],1-role)
            orders=idle=worst=0
            switched=401
            events=[]
            for t in range(400):
                if full or switched>t:
                    a=policy.act_batch([obs])[0]
                    actor=policy.sessions[0].response
                    if getattr(actor,'replenishing',False) and switched>t: switched=t
                else:
                    a=prov(actor,z)
                if other in ('neural','noisy','temp','team','rush'): b=who.act_batch([obs])[0]
                elif other=='random': b=int(rng.integers(6))
                else:b=greedy(obs,1-role,rng,other)
                z1,r=step(k,z,*((b,a) if role else (a,b)))
                if trace and (t%20==0 or z[2:4]!=z1[2:4]):
                    events.append([t,z[role]//4,z[1-role]//4,a,b,z1[2+role],z1[3-role],z1[4],z1[5]])
                idle=idle+1 if z[4]==z1[4] else 0
                worst=max(worst,idle)
                orders+=r; z=z1; obs=decode(k,z,t+1)
            rows.append(dict(id=spec['id'],seed=seed,episode=j,role=role,tag=name,orders=orders,idle=worst,lock=switched,events=events))
    print(spec['id'], [sum(r['orders'] for r in rows if r['tag']==v) for v in modes],flush=True)
    return rows
def summary(rows,modes):
    answer={}
    for label, subset in [('all',rows),('generated',[r for r in rows if r['seed']>10]),('public',[r for r in rows if r['seed']<10])]:
        if not subset: continue
        answer[label]={}
        def select(v): return [r for r in subset if r['tag']==v]
        base=select('base')
        for name in modes:
            records=select(name)
            assert [(r['seed'],r['episode'],r['role']) for r in base]==[(r['seed'],r['episode'],r['role']) for r in records]
            totals=[r['orders'] for r in records]
            diff=[x-r['orders'] for x,r in zip(totals,base)]
            answer[label][name]=dict(n=len(totals),mean=mean(totals),zero=totals.count(0),wins=sum(x>0 for x in diff),
                                  losses=sum(x<0 for x in diff),delta=mean(diff),idle=mean(r['idle'] for r in records))
            print(label,name,answer[label][name],flush=True)
    return answer
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--offset',type=int,default=180040)
    parser.add_argument('--n',type=int,default=4)
    parser.add_argument('--modes',nargs='+',default=['base'])
    parser.add_argument('--span',type=int,nargs=2,default=[61100,61110])
    parser.add_argument('--out',default='explore')
    parser.add_argument('--other',default='neural')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--trace',action='store_true')
    args=parser.parse_args()
    work=[(s,args.offset,args.n,args.modes,args.other,args.full,args.trace) for s in [8,*range(*args.span)]]
    start=time.perf_counter()
    with ProcessPoolExecutor(min(3,len(work))) as pool: rows=sum(pool.map(evaluate,work),[])
    data=dict(config=vars(args),hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [Path(__file__).resolve(),HERE/'feed.py',BASE/'src/hatch.py',BASE/'logs/neural_partner.npz']},
              rows=rows,summary=summary(rows,args.modes),seconds=time.perf_counter()-start)
    (HERE/(args.out+'.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
