"""Probe in-episode partner adaptation on four distinct starting configurations."""
from pathlib import Path
import os,sys,hashlib,time,json,argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
from collections import defaultdict
HERE=Path(__file__).resolve().parent
R=HERE.parents[2]/"lab4-v6"
if not (R/"src"/"context_policy.py").exists():R=HERE.parents[1]/"v6"
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
sys.path[:0]=[str(R/"src"),str(R/"build/zoo6")]
import robust,responder
from submission import Agent
from core import kitchen
from dynamics import initial,decode,encode,step
from partner6 import Partner
from neural_partner import Neural
from arena.maps import FAMILIES,generate
import forecast7
base=robust.Robust.observe
@lru_cache(None)
def actors(style):
    return Agent(R/"src"), (Neural(R) if style=="neural" else Partner(style))
def sample(job):
    i,s,style,n,offset,modes=job
    agent,partner=actors(style)
    rows=[]
    for j in range(n):
        role=j%2;seed=offset+i*1000+j
        pair={}
        for mode in modes:
            forecast7.install(mode)
            obs=initial(s,seed)
            if (j//2)%2:obs["players"].reverse()
            k=kitchen(obs);z=encode(k,obs)
            agent.reset([seed+100],role);partner.reset([seed+200],1-role)
            orders=coord=active=used=collisions=0; tic=time.perf_counter()
            for t in range(400):
                a=agent.act_batch([obs])[0]
                b=partner.act_batch([obs])[0]
                old=z
                z,r=step(k,z,*((b,a) if role else (a,b)))
                ep=agent.sessions[0]
                if ep.response.generic.mode>=robust.COORDINATED:
                    coord+=1
                    active+=int(ep.response.special)
                used+=int(getattr(ep.response.generic,'applied',False))
                collisions+=int(k.moves[old[role]][a]//4!=z[role]//4)
                orders+=r
                obs=decode(k,z,t+1)
            pair[mode]=dict(orders=orders,coordinated=coord,special_coord=active,used=used,collisions=collisions,seconds=time.perf_counter()-tic)
        rows.append(dict(seed=seed,role=role,pair=pair))
    print(s["id"],style,*(sum(x["pair"][j]["orders"] for x in rows) for j in modes),flush=True)
    return dict(layout=s,style=style,split="public" if i<10 else "new",rows=rows)
def main():
    start=time.perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument('--gen',type=int,nargs='*',default=[92701])
    p.add_argument('--offset',type=int,default=9772150)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--out',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    p.add_argument('--style',nargs='+',default=['team','neural'])
    p.add_argument('--maps',type=int,nargs='*',default=list(range(10)))
    p.add_argument('--families',nargs='+',default=FAMILIES)
    a=p.parse_args()
    specs=json.loads((R/"public-maps.json").read_bytes())
    layouts=[(i,specs[i])for i in a.maps]+[(i+10,generate(f,seed)) for i,(f,seed) in enumerate((f,seed) for seed in a.gen for f in a.families)]
    jobs=[(i,s,style,a.n,a.offset,a.modes) for i,s in reversed(layouts) for style in a.style]
    with ProcessPoolExecutor(a.workers) as pool: res=list(pool.map(sample,jobs))
    for sty in a.style:
        for split in ("public","new"):
            rows=[r["pair"] for s in res if s["split"]==split and s["style"]==sty for r in s["rows"]]
            if not rows: continue
            for mode in a.modes:
                diffs=[r[mode]["orders"]-r[a.modes[0]]["orders"] for r in rows]
                print(sty,split,mode,len(rows),round(mean(r[mode]["orders"] for r in rows),3),sum(diffs),sum(d>0 for d in diffs),sum(d<0 for d in diffs),round(mean(r[mode]["used"] for r in rows),1),round(mean(r[mode]["seconds"] for r in rows),3),flush=True)
    manifest=dict(line.split() for line in (R/"logs/manifest.txt").read_text(encoding="utf-8-sig").splitlines())
    sha=manifest.pop("oj.zip")
    assert all(hashlib.sha256((R/"src"/name).read_bytes()).hexdigest()==value for name,value in manifest.items())
    out=dict(config=vars(a),seconds=time.perf_counter()-start,archive_sha256=sha,results=res)
    (HERE/(a.out+'.json')).write_text(json.dumps(out,separators=(',',':')))
    print("seconds",out["seconds"])
if __name__=="__main__":main()

