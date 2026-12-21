"""Pair original V6 with a relaxed coordinated-controller threshold on development partners.
Run python -E -B build/adapt6/test.py. Set --second to run a second disjoint set of starts/maps.
"""
import os,sys,json,time,hashlib,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
sys.path[:0]=[str(R/"src"),str(R/"build/zoo6")]
import robust
from submission import Agent
from core import kitchen
from dynamics import initial,decode,encode,step
from partner6 import Partner
from neural_partner import Neural
from arena.maps import FAMILIES,generate
baseline=robust.Robust.observe
def relaxed(self,z):
    valid=self.prev is not None
    baseline(self,z)
    n=self.n-1
    if valid and n>=10 and self.moves>=.12*n and self.pred_error+1.4<min(self.scores):
        rate=self.pred_error*.008/(1-.992**n)
        if rate<.17:
            self.mode=self.option+robust.COORDINATED
            self.error=rate
@lru_cache(None)
def actors(style):
    return Agent(R/"src"), (Neural(R) if style=="neural" else Partner("team"))
def sample(job):
    i,s,style,n,offset=job
    agent,partner=actors(style)
    rows=[]
    for j in range(n):
        role=j%2;seed=offset+i*1000+j
        pair=[]
        for mode in (baseline, relaxed):
            robust.Robust.observe=mode
            obs=initial(s,seed)
            if (j//2)%2:obs["players"].reverse()
            k=kitchen(obs);z=encode(k,obs)
            agent.reset([seed+100],role);partner.reset([seed+200],1-role)
            orders=coord=active=0
            for t in range(400):
                a=agent.act_batch([obs])[0]
                b=partner.act_batch([obs])[0]
                z,r=step(k,z,*((b,a) if role else (a,b)))
                ep=agent.sessions[0]
                if ep.response.generic.mode>=robust.COORDINATED:
                    coord+=1
                    active+=int(ep.response.special)
                orders+=r
                obs=decode(k,z,t+1)
            pair.append(dict(orders=orders,coordinated=coord,special_coord=active))
        rows.append(dict(seed=seed,role=role,pair=pair))
    print(s["id"],style,*(sum(x["pair"][j]["orders"] for x in rows) for j in (0,1)),flush=True)
    return dict(layout=s,style=style,split="public" if i<10 else "new",rows=rows)
def main():
    start=time.perf_counter()
    parser=argparse.ArgumentParser()
    parser.add_argument("--second",action="store_true")
    args=parser.parse_args()
    gen=87502 if args.second else 87501
    offset=7852700 if args.second else 7752700
    layouts=json.loads((R/"public-maps.json").read_bytes())+[generate(f,gen) for f in FAMILIES]
    jobs=[(i,s,style,4,offset) for i,s in reversed(list(enumerate(layouts))) for style in ("team","neural")]
    with ProcessPoolExecutor(5) as pool:
        res=list(pool.map(sample,jobs))
    for sty in ("team","neural"):
        for split in ("public","new"):
            rows=[r["pair"] for s in res if s["split"]==split and s["style"]==sty for r in s["rows"]]
            diffs=[y["orders"]-x["orders"] for x,y in rows]
            print(sty,split,len(rows),*[round(mean(p[k]["orders"] for p in rows),3) for k in (0,1)],sum(diffs),sum(d>0 for d in diffs),sum(d<0 for d in diffs),flush=True)
    manifest=dict(line.split() for line in (R/"logs/manifest.txt").read_text(encoding="utf-8-sig").splitlines())
    sha=manifest.pop("oj.zip")
    assert all(hashlib.sha256((R/"src"/name).read_bytes()).hexdigest()==value for name,value in manifest.items())
    out=dict(generation_seed=gen,offset=offset,seconds=time.perf_counter()-start,archive_sha256=sha,results=res)
    (HERE/("second.json" if args.second else "first.json")).write_text(json.dumps(out,separators=(",",":")))
    print("seconds",out["seconds"])
if __name__=="__main__": main()

