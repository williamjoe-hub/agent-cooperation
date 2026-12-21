"""Small paired study on the supply side. Does changing the inactivity clock help?"""
from pathlib import Path
import os, sys, json, argparse, time, hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[n]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dynamics import initial, encode, decode, step
from core import kitchen
from submission import Agent
from neural_partner import Neural
from arena.maps import generate
import responder, hatch

def variant(actor,z):
    # Separate genuine pot progress from a repeated change of hand.
    prev=getattr(actor,'hatch_prev',None)
    if not prev: return hatch.provision(actor,z)
    k,i=actor.k,actor.i
    unchanged=prev[4]==z[4]
    if unchanged:
        shadow=list(prev)
        shadow[3-i]=z[3-i]
        actor.hatch_prev=tuple(shadow)
        if actor.hatch_delay==limit-1: actor.hatch_delay=22
    rescue=unchanged and actor.hatch_delay>=22
    old_counter=actor.hatch_delay
    a=hatch.provision(actor,z)
    if not rescue: return a
    actor.triggers=getattr(actor,'triggers',0)+1
    if mode=='pot': return a
    # Once soup is ready, stop feeding onions that can distract the cook.
    # Rearrange the dish near the cook or supply one even if stock is low.
    if min(z[4])!=0: return a
    s,h,mate=z[i],z[2+i],z[3-i]
    stock=dict(z[5]); free=[b for b in k.bridge if b not in stock]
    plates=[b for b in k.bridge if stock.get(b)==5]
    onions=[b for b in k.bridge if stock.get(b)==3]
    d=k.dist
    actor.hatch_delay=old_counter+1
    def move(target):
        action=k.first[target][s]
        if action==5 and h!=1: actor.hatch_delay=0
        return action
    if h==3:
        other=[c for c in k.counters if c not in k.bridge and c not in stock and s in d[c]]
        if other:return move(min(other,key=lambda c:d[c][s]))
    if h==5 and free:
        candidates=[b for b in free if b!=getattr(actor,'last_pick',None)]
        return move(min(candidates or free,key=lambda b:d[b].get(z[1-i],100)))
    if h==1:
        if onions and (mate==3 or not free):
            return move(min(onions,key=lambda b:d[b][s]))
        if mate==5 or mate==9:return 4
        sources=plates or [c for c in k.plates if s in d[c]]
        if sources:
            item=min(sources,key=lambda b:d[b][s])
            actor.last_pick=item
            return move(item)
    return a

@lru_cache(None)
def agents():
    return Agent(ROOT/'src'),Neural(ROOT)
def evaluate(task):
    global mode,limit
    seed,offset,n,modes=task
    policy,neural=agents()
    spec=json.loads((ROOT/'public-maps.json').read_bytes())[seed] if seed in (2,8) else generate('handoff',seed)
    rows=[]
    for name in modes:
        responder.provision=hatch.provision if name=='base' else variant
        mode=name.rstrip('0123456789')
        limit=int(name[len(mode):] or 23)
        for j in range(n):
            x=offset+64*seed+j
            obs=initial(spec,x); k=kitchen(obs)
            if j%2: obs['players'].reverse()
            z=encode(k,obs)
            role=int(z[0] not in k.feed)
            assert z[role] in k.feed
            policy.reset([x+199],role);neural.reset([x+800],1-role)
            orders=idle=worst=0
            for t in range(400):
                a=policy.act_batch([obs])[0]; b=neural.act_batch([obs])[0]
                z1,r=step(k,z,*((b,a) if role else (a,b)))
                idle=idle+1 if z[4]==z1[4] else 0
                worst=max(worst,idle)
                orders+=r; z=z1; obs=decode(k,z,t+1)
            rows.append(dict(id=spec['id'],seed=seed,episode=j,role=role,tag=name,orders=orders,idle=worst,
                             rescue_steps=getattr(policy.sessions[0].response,'triggers',0)))
    print(spec['id'], [sum(r['orders'] for r in rows if r['tag']==v) for v in modes],flush=True)
    return rows
def summary(rows,modes):
    answer={}
    for label, subset in [('all',rows),('generated',[r for r in rows if r['seed']>10]),('public',[r for r in rows if r['seed']<10])]:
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
    parser.add_argument('--offset',type=int,default=887411)
    parser.add_argument('--n',type=int,default=8)
    parser.add_argument('--modes',nargs='+',default=['base','pot23','pot13','plate23','plate13'])
    parser.add_argument('--out',default='trial')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    work=[(s,args.offset,args.n,args.modes) for s in [2,8,*range(47100,47110)]]
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool: rows=sum(pool.map(evaluate,work),[])
    data=dict(config=vars(args),hashes={str(p.relative_to(ROOT).as_posix()):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [Path(__file__).resolve(),ROOT/'src/hatch.py',ROOT/'logs/neural_partner.npz',ROOT/'logs/manifest.txt']},
              rows=rows,summary=summary(rows,args.modes),seconds=time.perf_counter()-start)
    (HERE/(args.out+'.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
