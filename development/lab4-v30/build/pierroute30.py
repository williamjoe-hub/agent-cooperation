"""Static route and work-counter encoding computed from visible geometry."""
from functools import lru_cache
from option25 import paths
@lru_cache(24)
def geometry(k):
    assert len(k.pots)==2 and len(k.onions)==len(k.plates)==len(k.goals)==1
    onion=k.onions[0];bowl=k.plates[0];exit0=k.goals[0];pots=k.pots
    def faces(c):
        return tuple((c-d)*4+j for j,d in enumerate((-k.w,k.w,1,-1))if c-d in k.floor)
    cs=k.onions+k.plates+k.goals+tuple(pots)+tuple(sorted(k.counters))
    seats={c:faces(c)for c in cs}
    degree={c:len(v)for c,v in seats.items()}
    for c in k.floor:degree[c]=sum(c+d in k.floor for d in (-k.w,k.w,1,-1))
    def travel(x,y):
        return min((paths(k,u)[y].d for u in seats[x]if y in paths(k,u)),default=90)
    speed=lambda n:(3*travel(onion,n)+travel(bowl,n)+travel(n,exit0),n)
    pots=tuple(sorted(pots,key=speed))
    via={};gain={};values=[]
    for wall in sorted(k.counters):
        a=travel(wall,onion);d=travel(wall,bowl)
        b=min(travel(wall,target)for target in pots)
        via[wall]=b
        rate=min(a+b-travel(onion,pot) for pot in pots)
        gain[wall]=min(a,d)
        if degree[wall]<2 or max(a,b)>=90:continue
        # High-capacity shelves shorten a loaded round trip without a return around the wall.
        primary=min(2*a+2*travel(wall,x)-2*travel(onion,x) for x in pots)
        delivery=2*d+2*b-2*min(travel(bowl,pot) for pot in pots)
        score=8*primary+2*max(a,b)+a+b
        values.append((min(score,8*delivery+2*max(d,b)+d+b+35),wall))
    shelves=tuple(w for _,w in sorted(values)[:4])
    return (onion,bowl,*pots,exit0,*shelves,*([-1]*(4-len(shelves)))),degree,via,gain
