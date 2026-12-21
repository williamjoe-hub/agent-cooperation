"""Screen alley variants against fixed external partners with compact dynamics."""
from pathlib import Path
from functools import lru_cache
import os,sys,json,hashlib,argparse,time
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
sys.path[0:0]=[str(R/'v5/src'),str(R/'build/zoo6'),str(HERE)]
from submission import Agent
from partner6 import Partner
from core import kitchen
from dynamics import initial,encode,decode,step
from neural_partner import Neural
from arena.maps import generate
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
import responder
from policy_lib import greedy
import numpy as np
normal=responder.provision
standard=responder.Responder.policy
def policy(actor,z,remaining):
    result=standard(actor,z,remaining)
    if getattr(actor,'alley_saved',None) is not None:
        actor.special=actor.alley_saved
        actor.alley_saved=None
    return result
def hook(actor,z):
    a=alley.propose(actor,z)
    if a is not None:
        actor.alley_saved=actor.special
        actor.special=True
        actor.count=getattr(actor,'count',0)+1
        return a
    return normal(actor,z)
@lru_cache(None)
def agent():return Agent(R/'v5/src')
def job(task):
    global alley
    import alley
    specid,sid,sty,role,n,modes=task
    seeds=list(range(sid,sid+n))
    ally=Partner(sty) if sty in ('rush','team') else Neural(R/'v5') if sty=='neural' else None
    us=agent()
    spec=generate('multiroom',specid)
    result={}
    for mode in modes:
        alley.MODE=mode
        responder.provision=normal if mode=='v5' else hook
        responder.Responder.policy=standard if mode=='v5' else policy
        us.reset([s+30 for s in seeds],role)
        if ally:ally.reset([s+60 for s in seeds],1-role)
        else:rngs=[np.random.default_rng(s+60) for s in seeds]
        obs=[initial(spec,s) for s in seeds]
        for o in obs[1::2]:o['players'].reverse()
        k=kitchen(obs[0]);zs=[encode(k,o)for o in obs];orders=[0]*n;idle=[0]*n; jams=[0]*n
        for t in range(400):
            actions=us.act_batch(obs)
            other=ally.act_batch(obs) if ally else [greedy(ob,1-role,rg,sty) for ob,rg in zip(obs,rngs)]
            for j,(z,a,b) in enumerate(zip(zs,actions,other)):
                v,r=step(k,z,*((b,a) if role else (a,b)))
                orders[j]+=r;idle[j]+=z==v
                jams[j]+=(a<4 and k.moves[z[role]][a]//4!=v[role]//4)
                zs[j]=v;obs[j]=decode(k,v,t+1)
        result[mode]=dict(orders=orders,idle=idle,jams=jams,overrides=[getattr(x.response,'count',0) for x in us.sessions])
    if specid==61310 and role==0 and sid==3201400 and n==4 and sty in ('rush','team') and 'v5' in modes:
        row=next(u for u in json.loads((R/'build/zoo6/probe.json').read_bytes())['results'] if u['role']==0 and u['name']==sty and u['map']==spec['id'])
        assert result['v5']['orders']==[x['orders'] for x in row['stats']]
    print(specid,sty,role,[(m,r['orders']) for m,r in result.items()],flush=True)
    return dict(specid=specid,seeds=seeds,partner=sty,role=role,result=result)
def summarize(rows,modes):
    out={}
    for sty in ['all',*sorted({row['partner']for row in rows})]:
        out[sty]={}
        for m in modes:
            def collect(k,mode=m):return sum([row['result'][mode][k] for row in rows if sty=='all' or row['partner']==sty],[])
            orders=collect('orders')
            base=collect('orders','v5')
            info=dict(n=len(orders),orders=round(mean(orders),4),zeros=orders.count(0),wins=sum(x>y for x,y in zip(orders,base)),losses=sum(x<y for x,y in zip(orders,base)),idle=round(mean(collect('idle')),2),overrides=round(mean(collect('overrides')),2))
            out[sty][m]=info
            print(sty,m,info)
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--n',type=int,default=4)
    a.add_argument('--seed',type=int,default=3201400)
    a.add_argument('--maps',nargs='+',type=int,default=[61310])
    a.add_argument('--roles',nargs='+',type=int,default=[0])
    a.add_argument('--styles',nargs='+',default=['team','rush'])
    a.add_argument('--modes',nargs='+',default=['v5','wait'])
    a.add_argument('--name',default='pilot')
    arg=a.parse_args();t=time.perf_counter()
    tasks=[(s,arg.seed+i*100,p,r,arg.n,arg.modes) for i,s in enumerate(arg.maps) for p in arg.styles for r in arg.roles]
    with ProcessPoolExecutor(3) as pool:rows=list(pool.map(job,tasks))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'alley.py',R/'v5/logs/manifest.txt']}
    out=dict(config=vars(arg),hashes=hashes,rows=rows,summary=summarize(rows,arg.modes),seconds=time.perf_counter()-t)
    (HERE/(arg.name+'.json')).write_text(json.dumps(out,indent=1))

