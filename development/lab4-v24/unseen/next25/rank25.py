"""Attribute post-match elapsed and CPU hotspots to policy branches without rerolling the partner."""
from paired25 import *
from collections import Counter
from functools import wraps
import express25,robust,freight24,station24,cross,terrain22,lastcall24,sprint12
import cProfile,pstats

def timing(j,name,model,n=2):
    m=load(j,name,n,'united24')
    agent=bench.agent()
    bench.install(model)
    marks=Counter()
    calls=Counter()
    tracker=[]
    def measure(o,f,k):
        old=getattr(o,f)
        @wraps(old)
        def wrap(*a,**kw):
            leaf=0.
            tracker.append(0.)
            t=time.perf_counter()
            res=old(*a,**kw)
            dt=time.perf_counter()-t
            leaf=tracker.pop()
            if tracker:tracker[-1]+=dt
            marks[k]+=dt-leaf
            calls[k]+=1
            return res
        setattr(o,f,wrap)
    for owner,f,label in [
        (robust.Robust,'choose','robust.choose'),(robust,'plan','robust.plan'),(robust,'alone','solo'),
        (express25.Indexed,'policy','express'),(express25,'solve','express.solve'),(cross.Cross,'policy','cross'),
        (station24,'attempt','station'),(freight24,'attempt','freight'),(freight24,'project','freight.project'),
        (freight24,'search','freight.search'),(sprint12,'choose','sprint'),(terrain22,'choose','terrain'),
        (lastcall24,'choose','lastcall'),(bench.Episode,'act','remaining')
    ]:measure(owner,f,label)
    if model in ('rapid25','carriage25'):
        import rapid25
        measure(rapid25,'solve','rapid.solve')
    if model=='carriage25':
        import carriage25
        measure(carriage25,'search','carriage.search')
    post=0.
    for i in range(2):
        agent.reset([1]*n,i)
        records=m['traces'][n*i:n*(i+1)]
        eps=[bench.Episode(agent,decode(core.kitchen(initial(m['m'],1)),tr[0][:6],0))for tr in records]
        for t in range(400):
            for e,tr in zip(eps,records):
                x=tr[t]
                if x[9]:continue
                ob=decode(e.k,x[:6],t)
                begin=time.perf_counter()
                if e.active:
                    e.active=False
                    a=e.original_act(ob)
                else:a=e.act(ob)
                if a!=x[6]:raise ValueError((j,name,i,t,a,x[6]))
                if t>=20:post+=time.perf_counter()-begin
        print('side',i,'post',round(post,3),'memory',mem(),flush=True)
    print(j,name,model,m['scores'],round(post,3),mem(),flush=True)
    for key,d in marks.most_common():
        if d>=.02:print(key,calls[key],round(d,4),round(100*d/max(.0001,sum(marks.values())),2),flush=True)
    for f in [robust.plan,robust.alone,express25.solve,freight24.search,freight24.project]:
        if hasattr(f,'cache_info'):print(f.__module__,f.__name__,f.cache_info())
if __name__=='__main__':timing(int(sys.argv[1]),sys.argv[2],sys.argv[3])

