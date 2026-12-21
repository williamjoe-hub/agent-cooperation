"""Frozen, paired development comparison in compact simulator."""
from train import D,R,S,initial,sys,np
import time,argparse,json,os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
sys.path.append(str(R/'build/zoo6'))
from partner6 import Partner
from core import kitchen
from dynamics import step,encode,decode
from submission import Agent
from policy_lib import greedy
import responder,reconnect

@lru_cache(None)
def template():
    return Agent(R/'src')
@lru_cache(None)
def model(sty):
    if sty in ('team','rush'):return Partner(sty)
    if sty=='neural':
        from neural_partner import Neural
        return Neural(R)
@lru_cache(None)
def table(tag,i):
    with np.load(D/f'{tag}-{i}.npz') as data:
        return tuple(data[k] for k in ('key','a','q'))
base=reconnect.search
def run(job):
    i,sty,modes,offset,n=job
    agent=template()
    spec=S[i]
    board=tuple(map(tuple,initial(spec,0)['objects']))
    old=agent.table.get(board)
    mate=model(sty)
    start=time.perf_counter()
    summary={}
    for mode in modes:
        if old is None:agent.table.pop(board,None)
        else:agent.table[board]=old
        reconnect.search=base
        if mode!='v6':
            if mode=='best':
                picked=json.loads((D/'selection.json').read_bytes())["picked"]
                if str(i) in picked: agent.table[board]=table(picked[str(i)],i)
            else:agent.table[board]=table(mode,i)
        rows=[]
        for j in range(n):
            role=j%2;seed=offset+i*1000+j
            obs=initial(spec,seed)
            if (j//2)%2:obs['players'].reverse()
            k=kitchen(obs);z=encode(k,obs)
            agent.reset([seed+100],role)
            if mate:mate.reset([seed+200],1-role)
            else:rng=np.random.default_rng(seed+200)
            end=[]
            for t in range(400):
                a=agent.act_batch([obs])[0]
                b=mate.act_batch([obs])[0] if mate else greedy(obs,1-role,rng,sty)
                z,r=step(k,z,*((b,a) if role else (a,b)))
                if r:end.extend([t]*r)
                obs=decode(k,z,t+1)
            rows.append(dict(seed=seed,role=role,orders=len(end),times=end,counts=agent.sessions[0].response.selections))
        summary[mode]=rows
    if old is None:agent.table.pop(board,None)
    else:agent.table[board]=old
    print(i,sty,*[sum(v['orders'] for v in rr) for rr in summary.values()],round(time.perf_counter()-start,1),flush=True)
    return dict(idx=i,sty=sty,modes=summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['v6','smooth'])
    p.add_argument('--maps',nargs='+',type=int,default=[9,7,8,4,3,1,2,6,5,0])
    p.add_argument('--styles',nargs='+',default=['balanced','delivery','patient','rush'])
    p.add_argument('--offset',type=int,default=784250)
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--name',default='pilot')
    a=p.parse_args()
    start=time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        results=list(pool.map(run,[(i,sty,a.modes,a.offset,a.n) for i in a.maps for sty in a.styles]))
    for i in a.maps:
        print(i,*(sum(v['orders'] for row in results if row['idx']==i for v in row['modes'][m]) for m in a.modes))
    (D/(a.name+'.json')).write_text(json.dumps(dict(config=vars(a),results=results,seconds=time.perf_counter()-start)))
    print('seconds',time.perf_counter()-start)

