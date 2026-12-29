"""Isolate the post-opening inference CPU profile with exact controls."""
from paired25 import *
import pstats,cProfile,traceback
import cross,robust,sprint12,freight24
from collections import Counter
j,name,v=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
variant=sys.argv[4]if len(sys.argv)>4 else 'united24'
root='united24'
rec=load(j,name,2,root)
agent=bench.agent()
i=v//2
agent.reset([5],i)
tr=rec['traces'][v]
obs=initial(rec['m'],9035707+299932*j+1999*(v%2))
if v%2:obs['players'].reverse()
e=bench.Episode(agent,obs)
k=e.k
bench.install(variant)
print('starting',j,name,v,variant,e.response.generic.option,e.response.reference.option,bench.mem(),flush=True)
cp=cProfile.Profile()
start=time.perf_counter()
timings=Counter()
calls=Counter()
for t,x in enumerate(tr):
    if x[9]:continue
    ob=decode(k,x[:6],t)
    if t==20:cp.enable()
    now=time.perf_counter()
    if e.active:
        e.active=False
        a=e.original_act(ob)
    else:a=e.act(ob)
    g=e.response.generic
    r=e.response.reference
    cat='cross'if not e.response.special else 'special'+str(g.mode)
    timings[cat]+=time.perf_counter()-now
    calls[cat]+=1
    if a!=x[6]:
        if os.getenv('CHECK'):raise AssertionError((t,a,x[6]))
        print('mismatch',t,a,x[6]);break
    if t%100==99:print('at',t,mem(),round(time.perf_counter()-start,2),timings,flush=True)
cp.disable()
print('done',mem(),timings,calls)
stats=pstats.Stats(cp)
stats.strip_dirs().sort_stats('cumulative').print_stats(50)
stats.sort_stats('tottime').print_stats(40)
for f in [cross.Cross.expansion,robust.Planner.walk,cross.cached_search,robust.plan,cross.expand,cross.intend,robust.intent,sprint12.solve,freight24.search]:
    if hasattr(f,'cache_info'):print(f.__module__,f.__qualname__,f.cache_info(),flush=True)
