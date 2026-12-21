"""Compact paired development test. Fixed side within each pair, role alternated by job."""
from pathlib import Path
import os,sys,time,json,hashlib,argparse
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from multiprocessing import get_context
from functools import lru_cache
from importlib.util import spec_from_file_location,module_from_spec
D=Path(__file__).resolve().parent
R=D.parents[1]
V8=R/'v8' if (R/'v8').is_dir() else R.parent/'lab4-v8'
V=V8/'v7/v6' if (V8/'v7/v6').is_dir() else R.parent/'lab4-v7/v6'
B=R/'base'
sys.path[:0]=[str(B),str(R/'src'),str(V/'src'),str(V/'build/zoo6')]
from submission import Agent,Episode
from dynamics import step,encode,decode,initial
from core import kitchen
from arena.maps import generate
from policy_lib import greedy
import relay_handoff
prior=relay_handoff.response
def load(p):
    ss=spec_from_file_location(p.parent.name+'eval',str(p))
    obj=module_from_spec(ss)
    ss.loader.exec_module(obj)
    obj.V=V
    return obj
old=load(V8/'build/lab8.py');late=load(V8/'build/repeat/lab8.py')
@lru_cache(1)
def agent():return Agent(B)
def getmap(idx):return json.loads((R/'public-maps.json').read_bytes())[idx] if idx<10 else generate('handoff',idx)
def run(job):
    idx,side,name,n,seed,role,modes,tracing=job
    spec=getmap(idx)
    start=time.perf_counter()
    out=[]
    for mode in modes:
        ts=time.perf_counter()
        obs=[initial(spec,seed+r) for r in range(n)]
        for o in obs:
            if (role==1)==(side=='feed'):o["players"].reverse()
        k=kitchen(obs[0])
        states=[encode(k,o) for o in obs]
        assert all((z[role] in k.feed)==(side=='feed') for z in states)
        agent().reset([seed+101+j for j in range(n)],role)
        if name in ['balanced','delivery','patient']:
            rngs=[np.random.default_rng(seed+201+j) for j in range(n)]
            peer=lambda obs:[greedy(o,1-role,rng,name) for o,rng in zip(obs,rngs)]
        else:
            b=(late if name in ('quick','direct','shared') else old).peer(name)
            b.reset([seed+201+j for j in range(n)],1-role)
            peer=b.act_batch
        if mode:
            import lane9
            def hook(ep,z,r):
                a=lane9.action(ep,z,r,mode)
                return a if a is not None else prior(ep,z,r)
            relay_handoff.response=hook
        else:relay_handoff.response=prior
        orders=[0]*n
        transfer=[[] for j in range(n)]
        metrics=[[0]*10 for j in range(n)]
        traces=[[] for j in range(n)]
        totals=0
        feeder=role if side=='feed' else (1-role)
        cook=1-feeder
        for t in range(400):
            tick=time.perf_counter()
            u=agent().act_batch(obs)
            totals+=time.perf_counter()-tick
            v=peer(obs)
            if role:u,v=v,u
            for j,(x,y) in enumerate(zip(u,v)):
                z=states[j]
                f,h=z[feeder+2],z[cook+2]
                m=metrics[j]
                a,b=(x,y) if feeder==0 else (y,x)
                if tracing:traces[j].append((z[feeder],z[cook],f,h,z[4],z[5],a,b))
                new,d=step(k,z,x,y)
                if new[feeder+2]!=f and f!=1:
                    c=z[feeder]//4+(-k.w,k.w,1,-1)[z[feeder]%4]
                    transfer[j].append((t,c,f,0))
                if new[cook+2]!=h and h==1:
                    c=z[cook]//4+(-k.w,k.w,1,-1)[z[cook]%4]
                    transfer[j].append((t,c,new[cook+2],1))
                if min(z[4])==0:m[0]+=1
                if min(z[4])==0 and h==1:m[1]+=1
                if min(z[4])==0 and h==3:m[2]+=1
                if min(z[4])==0 and h==5:m[3]+=1
                if h==1:m[4]+=1
                if h==3:m[5]+=1
                if h==5:m[6]+=1
                if a==4:m[7]+=1
                if b==4:m[8]+=1
                if z[cook]==new[cook]:m[9]+=1
                states[j]=new;orders[j]+=d
                obs[j]=decode(k,new,t+1)
        if tracing:
            (D/f'trace{idx}-{side}-{name}-{role}-{mode}.json').write_text(json.dumps(traces,separators=(',',':')))
        out.append(dict(idx=idx,side=side,role=role,name=name,mode=mode,seed=seed,orders=orders,act_time=totals,seconds=time.perf_counter()-ts,metrics=metrics,transfer=transfer if tracing else None))
    return out
def summarize(rows):
    for name in ['all']+sorted(set(r['name'] for r in rows)):
        for side in ['feed','cook']:
            subset=[v for v in rows if v['side']==side and (v['name']==name or name=='all')]
            if not subset:continue
            modes=sorted({v['mode'] for v in subset})
            groups=[np.array([j for v in subset if v['mode']==mode for j in v['orders']]) for mode in modes]
            print(name,side,len(groups[0]),list(zip(modes,[round(float(g.mean()),3) for g in groups],[int((g-groups[0]).sum()) for g in groups],[int((g==0).sum()) for g in groups])),flush=True)
def main():
    t=time.perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--idx',type=int,nargs='+',default=[])
    p.add_argument('--first',type=int,default=918000)
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--partners',nargs='+',default=['team','direct','rush'])
    p.add_argument('--modes',type=int,nargs='+',default=[0])
    p.add_argument('--sides',nargs='+',default=['feed','cook'])
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--seed',type=int,default=23900100)
    p.add_argument('--roles',type=int,nargs='+',default=[])
    p.add_argument('--trace',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    c=p.parse_args()
    jobs=[(idx,side,name,c.n,c.seed+1000*j+role*10100,role,c.modes,c.trace)
          for j,idx in enumerate(c.idx+list(range(c.first,c.first+c.count)))
          for name in c.partners for side in c.sides for role in (c.roles or [j%2])]
    data=[]
    with get_context('spawn').Pool(c.workers) as pool:
        for block in pool.imap_unordered(run,jobs):
            data.extend(block)
            print(block[0]['idx'],block[0]['side'],block[0]['name'],[sum(v['orders']) for v in block],round(time.perf_counter()-t,1),flush=True)
    (D/(c.tag+'.json')).write_text(json.dumps(dict(args=vars(c),seconds=time.perf_counter()-t,rows=data),separators=(',',':')))
    summarize(data)
if __name__=='__main__':main()
