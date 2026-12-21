"""Local-only counterfactual paired trials in compact simulator."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, sys, time, os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from core import kitchen
from dynamics import encode, decode, initial, step
from neural_partner import Neural
from submission import Agent
from responder import Responder
from plate_guard import plate_guard
from statistics import fmean
from arena.maps import generate
from functools import lru_cache

policy=Responder.policy
def guarded(self,z,remaining):
    a=policy(self,z,remaining)
    if limit<0: return a
    alt=plate_guard(self.k,z,self.i,self.special,limit)
    if alt is None or alt==a: return a
    self.reset_motion()
    self.generic.last=self.last=alt
    events.append(400-remaining)
    return alt
Responder.policy=guarded

@lru_cache(None)
def loaded():
    return (Agent(SRC),Neural(ROOT),json.loads((OUT/"replay-97008001.json").read_bytes()))

def run(job):
    global events,limit
    index,group,idx,limits = job
    agent,other,raw = loaded()
    spec = generate("handoff",index) if index>=100 else json.loads((ROOT/"public-maps.json").read_bytes())[index]
    role=idx%2
    if group=="original":
        recorded=raw["rows"][role]
        seed=recorded["env_seeds"][idx]
        ref=recorded["orders"][idx]
        start=raw["batch"][role*16+idx][0][0]
        start=(*start[:4],tuple(start[4]),tuple(map(tuple,start[5])))
        k=kitchen(raw["frames"][0]["obs"])
    else:
        seed=98_000_000+index*1000+idx
        ob=initial(spec,seed)
        k=kitchen(ob)
        if idx%2:
            p,q=ob["players"]
            p["position"],q["position"]=q["position"],p["position"]
        start=encode(k,ob)
        ref=None
    assert start[role] in k.feed
    totals=[]
    triggers=[]
    previous=OUT/f"guard-{index}-{group}.json"
    for limit in limits:
        if limit in (-1,0) and previous.is_file() and 1 in limits:
            result=json.loads(previous.read_bytes())["rows"][idx]
            totals.append(result["orders"][limit+1])
            triggers.append(result["triggers"][limit+1])
            continue
        events=[]
        agent.reset([seed+100*(1+role)],role)
        other.reset([seed+100*(2-role)],1-role)
        z=start
        total=0
        for t in range(400):
            ob=decode(k,z,t)
            a=agent.act_batch([ob])[0]
            b=other.act_batch([ob])[0]
            z,r=step(k,z,*((b,a) if role else (a,b)))
            total+=r
        totals.append(total)
        triggers.append(events)
    return dict(map=spec["id"],group=group,idx=idx,role=role,env=seed,initial=start,reference=ref,orders=totals,triggers=triggers)

def report(rows,limits):
    base=[r['orders'][0] for r in rows]
    out=[]
    for i,lim in enumerate(limits):
        vs=[r["orders"][i] for r in rows]
        stats=dict(limit=lim,n=len(vs),mean=fmean(vs),zero=vs.count(0),
                   wins=sum(a>b for a,b in zip(vs,base)),losses=sum(a<b for a,b in zip(vs,base)),
                   hi=sum(b>=7 for b in base),hi_losses=sum(a<b and b>=7 for a,b in zip(vs,base)),
                   changed=sum(bool(r["triggers"][i]) for r in rows))
        out.append(stats)
    return out

if __name__=="__main__":
    tic=time.perf_counter()
    limits=(-1,0,1) if "--wide" not in sys.argv else (-1,0,8)
    sets=[(8,"original",16),(8,"new",32),(2,"new",16)]
    if 1 in limits:
        sets.extend([(34619,"new",8),(34620,"new",8),(34621,"new",8)])
    allrows=[]
    with ProcessPoolExecutor(2) as pool:
        for index,group,n in sets:
            rows=list(pool.map(run,[(index,group,i,limits) for i in range(n)]))
            allrows.extend(rows)
            stats=report(rows,limits)
            rec=dict(index=index,group=group,stats=stats,rows=rows)
            prefix="guard" if 1 not in limits else "narrow"
            (OUT/f"{prefix}-{index}-{group}.json").write_text(json.dumps(rec,indent=2))
            print(index, group,round(time.perf_counter()-tic,1),stats,flush=True)
            print([(r["idx"],r["reference"],r["orders"]) for r in rows],flush=True)
    print("new",report([r for r in allrows if r["group"]=="new"],limits))
