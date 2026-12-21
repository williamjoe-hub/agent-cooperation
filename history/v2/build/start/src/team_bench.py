"""Deterministic self-play benchmark, against the compact transition model."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import time
import numpy as np

from arena.maps import generate, FAMILIES
from core import kitchen, choose
from dynamics import encode, initial, step, decode
from team import Team, _plan

ROOT = Path(__file__).resolve().parents[1]
model = dict(np.load(ROOT/'src/model.npz'))


def run(args):
    spec, episodes, width = args
    obs = [initial(spec,23+i) for i in range(episodes)]
    for i,o in enumerate(obs):
        if i%2:
            o['players'].reverse()
    start = time.perf_counter()
    k = kitchen(obs[0])
    option = choose(k.vector,model)
    agents = [Team(option) for _ in obs]
    if width:
        plans = [_plan(k,encode(k,o),400,option,width)[1] for o in obs]
    else:
        for i,o in enumerate(obs):
            agents[i].pair(o)
        plans = [a.actions for a in agents]
    elapsed = time.perf_counter()-start
    orders, fins = [], []
    for i,path in enumerate(plans):
        st=encode(k,obs[i])
        count=0
        for action in path:
            st,n=step(k,st,*action)
            count+=n
        fins.append(len(path))
        if not width:
            for t in range(len(path),400):
                st,n=step(k,st,*agents[i].pair(decode(k,st,t)))
                count+=n
        orders.append(count)
    print(f"{spec['id']:23} {np.mean(orders):6.2f} {np.mean(fins):6.1f} {elapsed:7.3f}s {orders}",flush=True)
    return dict(name=spec["id"], orders=orders, elapsed=elapsed,
                mean=float(np.mean(orders)), width=width, option=option)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=0)
    p.add_argument('--episodes',type=int,default=16)
    p.add_argument('--extra',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--name',default='team_bench')
    args=p.parse_args()
    public=json.loads((ROOT/'public-maps.json').read_bytes())
    specs=public+[generate(f,s) for f in FAMILIES for s in (7301,7302)]
    if args.extra:
        specs.extend(generate(f,s) for f in FAMILIES for s in range(9201,9207))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,[(s,args.episodes,args.width) for s in specs]))
    for label,part in [('known',rows[:10]),('new',rows[10:20]),('extra',rows[20:])]:
        if part:
            print(label,round(float(np.mean([r["mean"] for r in part])),4))
    (ROOT/'logs'/f"{args.name}.json").write_text(json.dumps(rows,indent=2))
    

if __name__=='__main__':
    main()
