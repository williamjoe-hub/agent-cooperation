"""Profile V5 on fresh development starts with learned teammates (compact, 400 steps)."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"v5"
sys.path[0:0]=[str(BASE/"src"),str(HERE)]
from partner6 import Partner
from core import kitchen
from submission import Agent
from arena.maps import generate,FAMILIES
from dynamics import initial,encode,decode,step
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from functools import lru_cache
import time,json,hashlib
from collections import Counter

@lru_cache(None)
def loaded():
    return Agent(BASE/"src")

def run(job):
    idx,spec,name,role,n=job
    envseed=3200000+idx*100
    seeds=list(range(envseed,envseed+n))
    agent=loaded()
    partner=Partner(name)
    agent.reset([s+30 for s in seeds],role)
    partner.reset([s+60 for s in seeds],1-role)
    obs=[initial(spec,s) for s in seeds]
    for o in obs[1::2]:
        o['players'].reverse()
    k=kitchen(obs[0])
    states=[encode(k,o) for o in obs]
    stats=[Counter() for _ in seeds]
    for t in range(400):
        acts=agent.act_batch(obs)
        others=partner.act_batch(obs)
        for i,(z,a,b,st) in enumerate(zip(states,acts,others,stats)):
            ep=agent.sessions[i]
            v,r=step(k,z,*((b,a) if role else (a,b)))
            st["orders"]+=r
            st["special"]+=int(ep.response.special)
            st["pose_model"]+=int(ep.response.generic.mode>=8)
            st["wander"]+=int(ep.response.generic.mode==7)
            st["bypass"]+=int(ep.response.special and ep.response.generic.error>.315)
            st["idle"]+=int(z==v)
            st["both_stuck"]+=int(z[:2]==v[:2] and z[2:4]==v[2:4])
            st["own_stuck"]+=int(z[role]==v[role] and z[2+role]==v[2+role])
            st['own_feed']+=int(z[role] in k.feed)
            st["ready"]+=int(min(z[4])==0)
            st["no_plate"]+=int(min(z[4])==0 and 5 not in z[2:4] and not any(h==5 for c,h in z[5]))
            st["all_cooked"]+=int(max(z[4])==0)
            st["wait"]+=int(a==4)
            st["mate_wait"]+=int(b==4)
            st["mate_alt_error"]+=ep.response.generic.error
            st["mate_greedy_error"]+=min(ep.response.scores)/max(ep.response.acc,1)
            states[i]=v
            obs[i]=decode(k,v,t+1)
    for st,ep in zip(stats,agent.sessions):
        st["ref"],st["lookup"],st["special"]=ep.response.selections
    print(spec['id'],name,role, [s['orders'] for s in stats],flush=True)
    return dict(map=spec['id'],split='public' if idx<10 else 'new',
                family=spec['family'],name=name,role=role,seeds=seeds,stats=stats)

def aggregate(rows):
    out={}
    for split in ("public","new"):
        for family in FAMILIES:
            for name in ("rush","team"):
                sub=[r for r in rows if (r['split'],r['family'],r['name'])==(split,family,name)]
                if not sub:continue
                stats=sum([r['stats'] for r in sub],[])
                key=f"{split}_{family}_{name}"
                out[key]={k:mean(s[k] for s in stats) for k in stats[0]}
                out[key]['zeros']=sum(not s['orders'] for s in stats)
                print(key, [round(out[key][k],2) for k in ("orders","special","pose_model","idle","ready","no_plate","mate_alt_error","mate_greedy_error","zeros")])
    return out

if __name__=="__main__":
    start=time.perf_counter()
    public=json.loads((BASE/"public-maps.json").read_bytes())
    new=[generate(f,61310) for f in FAMILIES]
    jobs=[(i,s,n,r,4) for i,s in enumerate(public+new) for n in ("team","rush") for r in (0,1)]
    hashes={str(p.relative_to(BASE.parent).as_posix()):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).resolve(),HERE/'partner6.py',HERE/'team.npz',HERE/'rush.npz',BASE/'logs/manifest.txt')}
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(run,jobs))
    info=dict(archive=hashes,results=rows,summary=aggregate(rows),seconds=time.perf_counter()-start)
    (HERE/'probe.json').write_text(json.dumps(info,indent=2),encoding="utf8")
