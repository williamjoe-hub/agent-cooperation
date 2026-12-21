"""Paired ablations of partner-aware responses on identical starts."""
import os,sys,json,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from collections import Counter
from statistics import mean
from hashlib import sha256
D=Path(__file__).resolve().parent
R=D.parents[1]
V=R/'v6' if (R/'v6/src').is_dir() else R.parent/'lab4-v6'
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
sys.path[:0]=[str(D),str(V/'src'),str(V/'build/zoo6'),str(V/'v5/src')]
import responder, robust, mixture
from core import kitchen
from submission import Agent
from dynamics import initial,step,encode,decode
from arena.maps import generate,FAMILIES
from neural_partner import Neural
from partner6 import Partner
from strangers import NoisyCook
from policy_lib import greedy
import numpy as np
S=json.loads((V/'public-maps.json').read_bytes())
observe,route=robust.Robust.observe,responder.narrow_route
@lru_cache(None)
def actors(sty):
    return Agent(V/'src'), (Neural(V) if sty=='neural' else NoisyCook() if sty=='noisy' else Partner(sty) if sty in ('rush','team','hold') else None)
def simulate(task):
    idx,m,sty,modes,offset,j0,j1=task
    actor,mate=actors(sty)
    trials=[]
    for mode in modes:
        robust.Robust.observe=observe
        responder.narrow_route=route
        if mode in ('filtered','mix','align','early'):
            robust.Robust.observe=lambda self,z:mixture.observe_alt(self,z,observe,mode)
            def route2(self,z,rem):
                v=mixture.propose(self,z,rem,mode)
                return route(self,z,rem) if v is None else v
            responder.narrow_route=route2
        elif mode!='v6':
            import plan7
            plan7.install(mode,route,observe)
        for j in range(j0,j1):
            seed=offset+idx*1000+j;role=j%2
            obs=initial(m,seed)
            if j//2%2:obs['players'].reverse()
            k=kitchen(obs);z=encode(k,obs)
            actor.reset([seed+100],role)
            if mate:mate.reset([seed+200],1-role)
            rng=np.random.default_rng(seed+200)
            stats=Counter()
            for t in range(400):
                a=actor.act_batch([obs])[0]
                b=mate.act_batch([obs])[0] if mate else greedy(obs,1-role,rng,sty)
                u,r=step(k,z,*((b,a) if role else (a,b)))
                e=actor.sessions[0]
                alt=e.response.generic
                if not e.active:
                    if e.response.special:
                        stats['coop' if alt.mode>=8 else 'solo' if alt.mode>=6 else 'other']+=1
                        if alt.error>.315:stats['uncertain']+=1
                stats['orders']+=r
                if a<4 and k.moves[z[role]][a]//4!=u[role]//4:stats['block']+=1
                if z[role+2]==3 and u[role+2]==1:stats['onions']+=1
                if z[role+2]==5 and u[role+2]==9:stats['deliver']+=1
                z=u;obs=decode(k,z,t+1)
            trials.append(dict(mode=mode,seed=seed,role=role,**stats))
    print(m['id'],sty,j0,*[sum(r['orders'] for r in trials if r['mode']==mo)for mo in modes],flush=True)
    return dict(index=idx,spec=m,style=sty,trials=trials)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('experiment')
    p.add_argument('--modes',nargs='+',default=['v6','mix','align','filtered'])
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--n',type=int,default=6)
    p.add_argument('--chunk',type=int,default=4)
    p.add_argument('--styles',nargs='+',default=['team','neural'])
    p.add_argument('--maps',nargs='*',type=int,default=[9,7,5,6,4])
    p.add_argument('--families',nargs='+',default=FAMILIES)
    p.add_argument('--gen',nargs='*',type=int,default=[])
    p.add_argument('--seed',type=int,default=9700123)
    cfg=p.parse_args()
    maps=[(i,S[i]) for i in cfg.maps]+[(20+i*5+FAMILIES.index(f),generate(f,g)) for i,g in enumerate(cfg.gen) for f in cfg.families]
    tasks=[(i,m,sty,cfg.modes,cfg.seed,j,min(j+cfg.chunk,cfg.n)) for j in range(0,cfg.n,cfg.chunk) for i,m in maps for sty in cfg.styles]
    begin=time.perf_counter()
    with ProcessPoolExecutor(cfg.workers) as pool:
        trials=list(pool.map(simulate,tasks))
    for s in cfg.styles:
        print(s,*[round(mean(r['orders'] for t in trials if t['style']==s for r in t['trials'] if r['mode']==mo),4) for mo in cfg.modes])
    snap={p.name:sha256(p.read_bytes()).hexdigest() for p in D.glob('*.py')}
    (D/(cfg.experiment+'.json')).write_text(json.dumps(dict(config=vars(cfg),trials=trials,code=snap,seconds=time.perf_counter()-begin)))
if __name__=='__main__':main()
