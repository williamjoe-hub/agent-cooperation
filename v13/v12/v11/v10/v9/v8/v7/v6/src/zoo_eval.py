"""120 JAX conditions. Three external neural partners in public kitchens and two in transfer."""
import argparse
from pathlib import Path
import platform, sys, time
from importlib.metadata import version
import heldout as h
from arena.maps import generate, FAMILIES
from arena.common import read_json, write_json, digest
import evaluate as ev
import numpy as np

R = h.ROOT
ZOO = R / "build/zoo6"
FROZEN = R / "v5/src"


def plan():
    public = ev.maps_for("quick")
    out = public + [dict(generate(f,s),split="new",generator_seed=s)
                    for f in FAMILIES for s in (64401,64402)]
    assert len({tuple(m["grid"]) for m in out}) == len(out) == 20
    old = {tuple(m["grid"]) for name in ["final","fresh","extra","blind","independent"]
           for m in read_json(R/"v5/logs"/(name+".json"))["maps"]}
    assert not old.intersection(tuple(m["grid"]) for m in out[10:])
    return out


def freeze(src):
    hashes = h.fingerprint(src)
    hashes["external"] = {str(p.relative_to(R).as_posix()):ev.sha(p) for p in
                           [ZOO/(n+".npz") for n in ["team","rush","hold"]]+
                           [ZOO/"partner6.py", R/"src"/"neural_partner.py",Path(__file__)] +
                           [FROZEN/p for p in ("core.py","cross.py","dynamics.py")]}
    return hashes


def run(job):
    index, spec, src, hashes = job
    assert freeze(src) == hashes
    from arena.engine import Engine
    sys.path[:0] = [str(ZOO),str(FROZEN)]
    from partner6 import Partner
    for n in ("core","cross","dynamics"):
        assert Path(sys.modules[n].__file__).resolve().parent == FROZEN
        del sys.modules[n]
    sys.path[:2] = [str(src)]
    from submission import Agent
    assert all(Path(sys.modules[p[:-3]].__file__).resolve().parent==src
               for p in hashes["agent"] if p.endswith(".py") and p[:-3] in sys.modules)
    def build(row,side):
        start=time.perf_counter()
        own = row["role"] in (-1,side)
        actor = Agent(str(src)) if own else Partner(row["partner"])
        actor.reset(row[f"seeds{side}"].copy(),side)
        if own:
            row["init_seconds"]=max(row.get("init_seconds",0.),time.perf_counter()-start)
        return actor.act_batch
    ev.make_actor=build
    partners=("rush","team","hold") if index<10 else ("team","hold")
    cfg=ev.seed_config(2001+index,spec)
    rows=[dict(map=spec["id"],family=spec["family"],split=spec["split"],policy="final",
               partner=p,role=i,**cfg) for p,i in [("self",-1)]+[(p,i) for p in partners for i in (0,1)]]
    ev.rollout(Engine(spec),rows)
    assert freeze(src)==hashes
    return index,rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--version",choices=["v5","v6"],required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--no-cache",action="store_true")
    a=p.parse_args()
    ver=a.version
    src=FROZEN if ver=="v5" else R/"src"
    hashes=freeze(src)
    runtime={n:version(n) for n in ("numpy","jax","jaxlib","jaxmarl","flax")}
    runtime["python"]=platform.python_version()
    specs=plan()
    since=time.perf_counter()
    records={}; todo=[]
    dest=R/"build/bench6"/digest([hashes,runtime,specs])[:20]
    dest.mkdir(parents=True,exist_ok=True)
    for idx,spec in enumerate(specs):
        path=dest/f"{idx}.json"
        if path.exists() and not a.no_cache:
            d=read_json(path)
            assert digest(d['rows'])==d['sha256']
            records[idx]=d['rows']
        else:todo.append((idx,spec,src,hashes))
    reused=len(records)
    if todo:
        with h.mp.get_context("spawn").Pool(a.workers,maxtasksperchild=1) as pool:
            for i,rows in pool.imap_unordered(run,todo,chunksize=1):
                records[i]=rows
                write_json(dest/f"{i}.json",dict(rows=rows,sha256=digest(rows)))
                print(ver,len(records),specs[i]["id"],round(time.perf_counter()-since,1),flush=True)
    assert freeze(src)==hashes
    data=dict(version=ver,workers=a.workers,hashes=hashes,simulator=runtime,seconds=time.perf_counter()-since,
              cached=reused,maps=specs,rows=sum([records[i] for i in range(len(specs))],[]))
    write_json(R/"logs"/f"zoo-{ver}.json",data)
    print(ver,len(data["rows"]),data["seconds"])


if __name__=="__main__":main()
