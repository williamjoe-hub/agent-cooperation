"""Matched V9 compact simulator test; all policies read only ordinary observations."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import json,time,sys,os,argparse,importlib.util
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
V8=next(p for p in (R/'v8',R.parent/'lab4-v8') if (p/'build/lab8.py').exists())
V6=next(p for p in (V8/'v7/v6',R.parent/'lab4-v7/v6') if (p/'src/arena').exists())
B=R/'src'
sys.path[:0]=[str(D/'frozen'),str(D),str(B),str(V6/'src'),str(V6/'build/zoo6')]
from submission import Agent
from core import kitchen
from dynamics import initial,encode,step,decode
from arena.maps import generate
import responder
import numpy as np
@lru_cache(None)
def peer(n):
    if n in ('balanced','patient','delivery'):
        import policy_lib
        b=policy_lib.ReferenceAgent.__new__(policy_lib.ReferenceAgent)
        b.config=dict(mode='greedy',style=n)
        return b
    s=V8/'build'/('repeat' if n in ('shared','direct','quick') else '')/'lab8.py'
    spec=importlib.util.spec_from_file_location('localpeer',s)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.peer(n)
@lru_cache(None)
def agent():return Agent(B)
old=responder.Responder.policy
def run(job):
    g,f,name,mode,n,offset,trace=job
    if mode!='base':
        from more9 import wrap
        responder.Responder.policy=wrap(old,mode)
    else:responder.Responder.policy=old
    a=agent();b=peer(name);m=json.loads((R/'public-maps.json').read_bytes())[int(f)]
    seeds=[g*1000+offset+s for s in range(n)]
    orders=[];stats=[];frames=[];latency=[]
    beg=time.perf_counter()
    for i in (0,1):
        j=1-i
        a.reset([u+101+i for u in seeds],i)
        b.reset([u+101+j for u in seeds],j)
        obs=[initial(m,u) for u in seeds]
        for o in obs[1::2]:o['players'].reverse()
        k=kitchen(obs[0]);zs=[encode(k,o) for o in obs]
        scores=[0]*n
        flags=[[0]*15 for _ in scores];rec=[[] for _ in scores]
        for t in range(400):
            clock=time.perf_counter();aa=a.act_batch(obs);latency.append(time.perf_counter()-clock);bb=b.act_batch(obs)
            for ix,z in enumerate(zs):
                sess=a.sessions[ix];r=sess.response;alt=r.generic
                x,y=aa[ix],bb[ix]
                u,reward=step(k,z,*((x,y) if not i else (y,x)))
                scores[ix]+=reward;zs[ix]=u;obs[ix]=decode(k,u,t+1)
                d=flags[ix];d[0]+=sess.active;d[1]+=r.special;d[2]+=alt.error;d[3]+=min(r.scores)/max(1,r.acc)
                d[4]+=z==u;d[5]+=int(z[i]==u[i]);d[6]+=int(z[j]==u[j]);d[7]+=z[2+i]==3 and u[2+i]==1;d[8]+=z[j+2]==3 and u[j+2]==1
                d[9]+=z[i+2]==9 and u[i+2]==1;d[10]+=z[j+2]==9 and u[j+2]==1;d[11]+=z[2+i]==5;d[12]+=z[j+2]==5
                d[13]+=int(min(z[4])==0)
                d[14]=getattr(r,'uses9',0)
                if trace:rec[ix].append([z[i]//4,z[j]//4,z[i+2],z[j+2],z[4],z[5],x,y,r.special,alt.mode,round(alt.error,2),reward])
        stats.extend(flags);orders.extend(scores);frames.extend(rec)
    return dict(g=g,f=f,name=name,mode=mode,n=n,offset=offset,orders=orders,stats=stats,frames=frames if trace else [],seconds=time.perf_counter()-beg,agent_sec=sum(latency),peak=max(latency))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',nargs='+',default=['multiroom','bottleneck'])
    p.add_argument('--modes',nargs='+',default=['base'])
    p.add_argument('--first',type=int,default=921000)
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--names',nargs='+',default=['team','neural','plain'])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--offset',type=int,default=111)
    p.add_argument('--trace',action='store_true')
    args=p.parse_args()
    jobs=[(g,f,name,mode,args.n,args.offset,args.trace) for g in range(args.first,args.first+args.count) for f in args.maps for name in args.names for mode in args.modes]
    with ProcessPoolExecutor(args.workers) as pool,(D/(args.tag+'.jsonl')).open('w') as out:
        futures=[pool.submit(run,j) for j in jobs]
        for fut in as_completed(futures):
            data=fut.result();print(json.dumps(data,separators=(',',':')),file=out,flush=True)
            print(data['g'],data['f'],data['name'],data['mode'],data['orders'],round(data['seconds'],2),flush=True)



