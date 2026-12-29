"""Paired counterfactual rollouts using recorded trajectories as fixed prefixes."""
from inspect_routes import get,step,D
from baseline import mem,clean
from time import perf_counter
import numpy as np
import importlib,sys,json,gc


def assess(plan,k,starts,moves,old,offset,links=300,window=45,full=False):
    new=[];timings=[]
    for z,p,n in zip(starts,moves,old):
        part=0
        for a,b in p[:offset]:
            z,h=step(k,z,a,b)
            part+=h
        t=perf_counter()
        value,path=plan.bridge(z,p[offset:],400-offset,n-part,links,window,full=full)
        timings.append(perf_counter()-t)
        if path:
            d=0
            for a,b in path:
                z,h=step(k,z,a,b);d+=h
            assert d>=value and len(path)<=400-offset,(d,value,offset,len(path),part)
            new.append(part+d)
        else:
            new.append(n)
    gain=[b-a for a,b in zip(old,new)]
    return gain,round(sum(timings),3)


def run(module,ms=None,params=None,offsets=(25,),links=300,window=45,full=False,out=None):
    Module=importlib.import_module(module)
    if not ms:
        ms=[int(p.stem.split('_')[-1]) for p in sorted((D/'records').glob('*.json')) if not p.stem.startswith('handoff')]
    data={}
    sums=[0]*len(offsets)
    for i,m in enumerate(ms):
        r,k,starts,moves=get(m)
        t0=perf_counter()
        try:
            plan=Module.Plan(k,**(params or {}))
            n=len(plan.states);e=len(plan.edges)
            setup=round(perf_counter()-t0,3)
            old=list(map(len,r['orders']))
            results=[assess(plan,k,starts,moves,old,t,links,window,full) for t in offsets]
            gains=[sum(q) for q,_ in results]
            sums=[a+b for a,b in zip(sums,gains)]
            tm=[t for _,t in results]
            data[m]={'baseline':old,'states':n,'edges':e,'setup':setup,'off':offsets,
                'gains':[q for q,_ in results],'total':gains,'times':tm,'geom':round(plan.geometry,3),
                'build':round(plan.build,3),'solve':round(plan.policy_time,3),'memory':mem()}
            print(i,m,n,e,setup,tm,gains,'subtotal',sums,'mem',mem()[1],flush=True)
            del plan
        except Exception:
            print('EXCEPTION',m,flush=True)
            raise
        finally:
            if out:(D/out).write_text(json.dumps(data))
        gc.collect()
    return data

if __name__=='__main__':
    module,out=sys.argv[1:3]
    ms=list(map(int,sys.argv[3:]))
    run(module,ms,offsets=(25,15,8,0),out=out)

