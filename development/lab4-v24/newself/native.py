"""Measure pure opening routes on predeclared development records."""
from inspect_routes import get,step,D
from baseline import mem
from sweep import assess
from time import perf_counter
import gc,json,sys,importlib


def test(module,tag,ms=None,cap=90000,lag=2,hold=3,sh=3,gap=4,scale=1.12,guard=12,params=None):
    if not ms:ms=[int(p.stem.split('_')[-1])for p in sorted((D/'records').glob('*.json'))if not p.stem.startswith('handoff')]
    data={};total=[0]*7
    mod=importlib.import_module(module)
    for i,m in enumerate(ms):
        r,k,starts,moves=get(m)
        old=list(map(len,r['orders']))
        t0=perf_counter()
        config=dict(cap=cap,lag=lag,sh=sh,gap=gap,scale=scale)
        if module=='events30':config.update(hold=hold)
        if params:config.update(**params)
        plan=mod.Plan(k,**config)
        init=round(perf_counter()-t0,3)
        first=[];last=[];pairs=[];matches=[]
        for z,v,p in zip(starts,old,moves):
            n,path=plan.bridge(z,((4,4),),400,0,500,0,True)
            count=0
            for a,b in path:
                z,h=step(k,z,a,b);count+=h
            assert len(path)<=400 and n==count,(m,n,count,len(path))
            first.append(n-v)
            last.append(len(path))
            pairs.append(len(path)>0 and path[0]==p[0])
            matches.append(next((j for j,ev in enumerate(path) if ev!=p[j]),len(path)))
        full=round(perf_counter()-t0-init,3)
        later,t1=assess(plan,k,starts,moves,old,guard,450,44,True)
        late,t2=assess(plan,k,starts,moves,old,25,450,44,True)
        counts=[sum(first),sum(max(0,x) for x in first),sum(x<0 for x in first),sum(pairs),sum(matches),sum(later),sum(late)]
        total=[a+b for a,b in zip(total,counts)]
        data[m]=dict(old=old,first=first,time=last,prefix=matches,states=len(plan.states),edges=len(plan.edges),init=init,bare=full,late=late,later=later,guard=guard)
        (D/tag).write_text(json.dumps(data))
        print(i,m,len(plan.states),init,'bare',full,'delta',counts,'cumulative',total,'mem',mem()[0],flush=True)
        del plan
        gc.collect()

if __name__=='__main__':
    test(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3:])))

