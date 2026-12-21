"""Late fallback ablation. Run python -E -B build/progress6/trial.py from the V6 root.
All decisions depend on visible observations. Simulation rewards only check the inferred order counter.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'adapt6'))
from test import R,actors,generate,initial,kitchen,step,encode,decode,ProcessPoolExecutor,mean,json,time,hashlib
import responder,submission
from context_policy import narrow_route,threshold
MODES=("off","wait48","wait64","v6")
SEEDS=(90911,90912,90913,90914)
OFFSET=8952100
act=submission.Episode.act

def watched(ep,obs):
    z=encode(ep.k,obs)
    old=getattr(ep,'last_seen',None)
    def count(q):
        return q[2:4].count(9)+sum(v==9 for c,v in q[5])
    if old is None:
        ep.response.last_order=0
    else:
        pickup=sum(old[i]==5 and z[i]==9 for i in (2,3))
        n=count(old)+pickup-count(z)
        assert n==ep.expected_orders
        if n:
            ep.response.last_order=obs["step"]
    ep.last_seen=z
    return act(ep,obs)

def simulate(job):
    idx,spec,style,first=job
    agent,mate=actors(style)
    submission.Episode.act=watched
    rows=[]
    for j in range(first,first+2):
        seed=OFFSET+idx*1000+j
        role=j%2
        out={}
        for mode in MODES:
            calls=0
            def wrap(actor,z,remaining):
                nonlocal calls
                delay=400-remaining-actor.last_order
                if mode=="off" or (mode.startswith("wait") and delay<int(mode[4:])):
                    return None
                action=narrow_route(actor,z,remaining)
                calls+=int(action is not None)
                return action
            responder.narrow_route=wrap
            obs=initial(spec,seed)
            if j//2%2:obs["players"].reverse()
            k=kitchen(obs);z=encode(k,obs)
            agent.reset([seed+100],role)
            mate.reset([seed+200],1-role)
            orders=collisions=0
            for t in range(400):
                a=agent.act_batch([obs])[0]
                b=mate.act_batch([obs])[0]
                u,r=step(k,z,*((b,a) if role else (a,b)))
                agent.sessions[0].expected_orders=r
                collisions+=int(a<4 and k.moves[z[role]][a]//4!=u[role]//4)
                orders+=r
                z=u
                obs=decode(k,z,t+1)
            out[mode]=dict(orders=orders,collisions=collisions,calls=calls)
        rows.append(dict(map=spec["id"],family=spec["family"],seed=seed,role=role,partner=style,results=out))
    print(spec["id"],style,first,*(sum(r["results"][m]["orders"] for r in rows) for m in MODES),flush=True)
    return rows

def summary(rows):
    out={}
    for m in MODES:
        orders=[r['results'][m]['orders'] for r in rows]
        diff=[v-r['results']['off']['orders'] for v,r in zip(orders,rows)]
        out[m]=dict(average=mean(orders),net=sum(diff),wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),zero=orders.count(0),calls=sum(r['results'][m]['calls'] for r in rows),collisions=sum(r['results'][m]['collisions'] for r in rows))
    return out

def main():
    begin=time.perf_counter()
    layouts=[generate(f,seed) for seed in SEEDS for f in ("ring","bottleneck")]
    print([(s['id'],threshold(kitchen(initial(s,0)))) for s in layouts],flush=True)
    jobs=[(i,s,sty,start) for start in (0,2,4) for sty in ("team","neural") for i,s in enumerate(layouts)]
    with ProcessPoolExecutor(6) as p:
        rows=sum(p.map(simulate,jobs),[])
    assert len(rows)==96 and len({(r["map"],r["seed"],r["partner"]) for r in rows})==96
    panels={"all":summary(rows)}
    for field in ("family","partner","role","map"):
        for label in sorted(set(r[field] for r in rows)):
            panels[str(label)]=summary([r for r in rows if r[field]==label])
    manifest=dict(line.split() for line in (R/"logs/manifest.txt").read_text(encoding="utf-8-sig").splitlines())
    sha=manifest.pop("oj.zip")
    assert all(hashlib.sha256((R/"src"/name).read_bytes()).hexdigest()==value for name,value in manifest.items())
    out=dict(seeds=SEEDS,offset=OFFSET,layouts=layouts,archive_sha256=sha,results=rows,panels=panels,seconds=time.perf_counter()-begin)
    (HERE/"trial.json").write_text(json.dumps(out,separators=(",",":")))
    for k,v in panels.items():
        print(k,*(round(v[m]["average"],4) for m in MODES),*(v[m]["net"] for m in MODES))
    print(out["seconds"])
if __name__=="__main__":main()
