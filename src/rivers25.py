"""Reserve narrow paths on loops, divided rooms and single-door kitchens that require a crossing."""
from functools import lru_cache
from work13 import area
from dynamics import encode
from weather25 import Log
from spring25 import forecast
MODE=0
@lru_cache(64)
def required(k):
    if len(k.pots)!=2 or len(k.goals)!=1 or len(k.onions)!=1 or len(k.plates)!=1:return False
    where=area(k)
    if where in (1,3):return True
    if where!=2:return False
    directions=(-k.w,k.w,1,-1)
    adj={c:tuple(c+d for d in directions if c+d in k.floor)for c in k.floor}
    def reach(sites):return {c+d for d in directions for c in sites if c+d in k.floor}
    source=reach(k.onions)
    sinks=reach(k.goals),reach(k.pots)
    for door in adj:
        seen=source-{door}
        if not seen:continue
        queue=list(seen)
        for u in queue:
            for v in adj[u]:
                if v not in seen and v!=door:
                    seen.add(v)
                    queue.append(v)
        if any(s-{door} and not seen&s for s in sinks):return True
    return False
def choose(e,o,old):
    k=e.k
    if not required(k):return old(e,o)
    if not hasattr(e,'rivers25'):e.rivers25=Log()
    r=e.rivers25
    gate=(2,1,2,0,2,2)[MODE]
    alg=(0,0,2,2,6,8)[MODE] if k.ring else 0
    a=forecast(k,encode(k,o),e.role,r,o['remaining'],gate,alg)
    return r.send(e,o,old,a)

