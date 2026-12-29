"""Timed solo itineraries that can absorb the visible partner's next job.

Between empty-hand events the shortest itinerary to each useful station face
is enough. The duration of a soup trip is a function of the ready timer.
"""
from functools import lru_cache
from robust import journeys

NEVER=10000
@lru_cache(1024)
def tasks(k,b,s,h,items):
    d=journeys(k,s,b)
    # operation: load a free pot, serve a locked pot, deliver carried soup
    out=[]
    if h==9:
        for g in k.goals:
            out.extend((9,0,m,f,()) for f,m in d.get(g,()))
        return tuple(out)
    if h==1:
        for c,v in items:
            if v!=9:continue
            for f,m in d.get(c,()):
                for g in k.goals:
                    out.extend((9,0,m+n,q,()) for q,n in journeys(k,f,b).get(g,()))
    for kind,ss in ((3,k.onions),(5,k.plates)):
        if h not in (1,kind):continue
        first=((s,()),) if h==kind else tuple(x for c in ss+tuple(c for c,v in items if v==kind) for x in d.get(c,()))
        for p,c in enumerate(k.pots):
            # Arrival at the same pot pose sooner always dominates a later one.
            legs={}
            for mid,pre in first:
                for f,m in journeys(k,mid,b).get(c,()):
                    if f not in legs or len(legs[f])>len(m)+len(pre): legs[f]=pre+m
            if kind==3:
                out.extend((3,p,m,f,()) for f,m in legs.items())
            else:
                for f,m in legs.items():
                    for g in k.goals:
                        out.extend((5,p,m,q,n) for q,n in journeys(k,f,b).get(g,()))
    return tuple(out)

def cool(t,u):return max(0,t-u) if t<=20 else t
def after(ts,p,span,kind):
    old=ts[p]
    new=(19 if old==21 else old-1) if kind==3 else 23
    t=cool(ts[1-p],span)
    return (t,new) if p else (new,t)

@lru_cache(32768)
def cost(k,b,s,ts,q):
    if not q:
        # Light preference for a useful position and ingredients left for later.
        return .07*min(k.dist[c][s]for c in k.onions)-.17*sum(23-max(v,20)for v in ts)
    best=NEVER
    for kind,p,m,f,n in tasks(k,b,s,1,()):
        if kind==3:
            if ts[p]<=20:continue
            dt=len(m)
        else:
            if ts[p]>20:continue
            dt=max(len(m),ts[p]+1)+len(n)
        v=dt+cost(k,b,f,after(ts,p,dt,kind),q-(kind==5))
        if v<best:best=v
    return best

@lru_cache(4096)
def shelves(k,b,s,h,it):
    options=[]
    d=journeys(k,s,b)
    occupied=dict(it)
    for c in k.counters:
        if c in occupied:continue
        for f,m in d.get(c,()):
            onward=k.plates if h==3 else k.onions
            e=min(k.dist[x][f] for x in onward)
            options.append((len(m)+e,len(m),m,f))
    return tuple(sorted(options)[:4])

def choose(k,b,s,h,ts,it,remain,partner=None,depth=3):
    # partner = upcoming (kind, pot, expected ticks). Replan on every observation.
    jobs=tasks(k,b,s,h,it)
    candidates=[]
    for kind,p,m,f,n in jobs:
        zero=ts
        delta=0
        wait=0
        if partner is not None:
            v,y,tm=partner
            if kind==v and y==p and tm<=len(m):
                if v==5 or ts[p]==21 or tm==len(m):continue
            if v==3:
                loaded=19+tm if ts[y]==21 else ts[y]-1
            else:
                loaded=23
                delta=1
            zero=(ts[0],loaded) if y else (loaded,ts[1])
        if kind==9:
            dt=len(m)
            end=tuple(cool(t,dt)for t in zero)
        else:
            t=ts[p]
            if partner is not None and y==p and tm<=len(m):
                if v==3 and ts[p]==21:
                    # Can meet a filling partner with a plate.
                    if kind!=5:continue
                    wait=max(0,tm+20-len(m))
                    t=0
                else:
                    t=zero[p]
            if kind==3:
                if t<=20:continue
                dt=len(m)
            else:
                if t>20:continue
                wait=max(wait,t+1-len(m),0)
                dt=len(m)+wait+len(n)
            e=zero[1-p]
            a=max(0,e-dt) if e<=20 or partner and 1-p==y and v==3 and ts[y]==21 else e
            new=(19 if t==21 else t-1)if kind==3 else 23
            end=(a,new)if p else(new,a)
        candidates.append((dt,f,end,int(kind!=3),m[:-1]+(4,)*wait+m[-1:]+n))
    if h in (3,5) and not candidates:
        for off,t,m,f in shelves(k,b,s,h,it):
            candidates.append((t,f,tuple(cool(w,t)for w in ts),0,m))
    if not candidates:return None
    for demand in range(depth,0,-1):
        best=NEVER
        for dt,f,end,reward,path in candidates:
            v=dt+cost(k,b,f,end,demand-reward)
            if v<best:
                best,chosen=v,path
        if best<=remain+.49 or demand==1 and best<NEVER:
            return chosen
    return None

