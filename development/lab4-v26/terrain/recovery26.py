"""When a cook occupies a station, search for an actual delivery on the rest of the floor."""
from functools import lru_cache
from heapq import heappush,heappop
from robust import journeys
from dynamics import step, encode
from work13 import area, enact
from concert26 import Member

@lru_cache(2048)
def detour(k,s,h,ts,it,y):
    """Best event sequence to one delivery, avoiding the other cook.

    Exclude inaccessible burners before choosing the next inventory. A plate
    for an unreachable ready soup may have to be left on a counter so that
    the second burner can be used.
    """
    reach=journeys(k,s,y)
    goal=k.goals[0]
    if goal not in reach:return ()
    pots=tuple((p,j) for j,p in enumerate(k.pots) if p in reach)
    if not pots and h!=9 and not any(v==9 and c in reach for c,v in it):return ()
    costs={}
    todo=[(0,(s,h,ts,it),())]
    best=()
    budget=225
    while todo and budget:
        d,node,seq=heappop(todo)
        if best and d>=len(best):break
        if d>costs.get(node,999):continue
        budget-=1
        s,h,ts,it=node
        routes=journeys(k,s,y)
        if h==9:
            candidate=seq+routes[goal][0][1]
            if not best or len(candidate)<len(best):best=candidate
            continue
        load=any(ts[j]>20 for p,j in pots)
        cook=any(ts[j]<=20 for p,j in pots)
        if h==1:
            options=[]
            if load:options.extend(k.onions)
            if cook:options.extend(k.plates)
            options.extend(c for c,v in it if v==9 or v==3 and load or v==5 and cook)
        else:
            options=[p for p,j in pots if (h==3)==(ts[j]>20)]
            if not options or (h==3 and cook and not seq):
                stock=dict(it)
                free=[c for c in k.counters if c in routes and c not in stock]
                options.extend(sorted(free,key=lambda c:len(routes[c][0][1]))[:2])
        for c in options:
            p=k.pots.index(c)if c in k.pots else -1
            if p>=0:
                hv=1 if h==3 else 9
                inv=it
            elif c in k.counters:
                items=dict(it)
                if h==1:hv=items.pop(c)
                else:items[c]=h;hv=1
                inv=tuple(sorted(items.items()))
            else:
                hv=3 if c in k.onions else 5
                inv=it
            for f,path in routes.get(c,()):
                dt=max(len(path),ts[p]+1 if h==5 and p>=0 else 0)
                if d+dt>108:continue
                new_ts=tuple((23 if h==5 else 19 if t==21 else t-1)if j==p else max(0,t-dt)if t<=20 else t for j,t in enumerate(ts))
                end=f,hv,new_ts,inv
                if d+dt>=costs.get(end,999):continue
                costs[end]=d+dt
                route=seq+path[:-1]+(4,)*(dt-len(path))+(5,)
                heappush(todo,(d+dt,end,route))
    return best

def provoke(k,s,h,v,ts,it,y,r):
    # A stationary cook can cover the sole access tile of a station. A useful
    # inventory change can open a different route for that cook.
    routes=journeys(k,s,y)
    shelf=dict(it)
    if h==1:
        places=[c for c,w in it if c in routes]
        places.extend(c for c in k.onions+k.plates if c in routes)
    elif h in (3,5):
        places=[c for c in k.counters if c in routes and c not in shelf]
        valid=[p for p,t in zip(k.pots,ts)if p in routes and (h==3 and t>20 or h==5 and t==0)]
        if valid:return min((routes[c][0][1]for c in valid),key=len)
    else:places=[]
    if not hasattr(r,'probed'):r.probed={}
    if places:
        c=min(places,key=lambda c:len(routes[c][0][1])+5*r.probed.get(c,0))
        r.probed[c]=r.probed.get(c,0)+1
        return routes[c][0][1]
    places=[c for c in routes if len(routes[c][0][1])>=4]
    if places:
        c=min(places,key=lambda c:2*abs(len(routes[c][0][1])-6)+6*r.probed.get(c,0))
        r.probed[c]=r.probed.get(c,0)+1
        return routes[c][0][1][:-1]
    return ()

def escape(k,z,i,r,horizon,mode):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if not hasattr(r,'backup'):
        r.backup=[]
        r.waiting=0
        r.solo_plans=0
        r.solo_deadline=0
    if r.backup:
        p,w,a=r.backup[-1]
        if p==(s,h,ts,it) and w==(q//4,v):
            r.backup.pop()
            return a
        r.backup.clear()
    if r.waiting:r.waiting-=1;return
    if horizon<4 or r.solo_plans>=45:return
    if not (r.still>=16 and r.peer_hand>=18 or r.still>=8 and r.dry>=19 or
            r.peer_hand>=34 and r.dry>=19 and r.last_hand>=16 or
            r.dry>=30 and r.last_hand>=15 and r.peer_hand>=19 or
            r.dry>=21 and r.count>=5):return
    r.solo_plans+=1
    seq=detour(k,s,h,ts,it,q//4)
    if not seq and mode and r.dry>=27 and r.still>=9 and r.peer_hand>=25:
        seq=provoke(k,s,h,v,ts,it,q//4,r)
    if not seq:
        r.waiting=5
        return
    before=(s,q,h,v,ts,it)
    for t,a in enumerate(seq[:min(horizon,34)]):
        p=before
        r.backup.append(((p[0],p[2],p[4],p[5]),(p[1]//4,p[3]),a))
        before,_=step(k,p,a,4)
    r.backup.reverse()
    return r.backup.pop()[2]

MODE=0
def choose(e,o,old):
    k=e.k
    if area(k)<0:return old(e,o)
    if not hasattr(e,'freeze26'):e.freeze26=Member()
    r=e.freeze26;i=e.role;z=encode(k,o)
    r.learn(k,z,i)
    a=escape(k,z,i,r,o['remaining'],MODE)if r.available()or r.dry>=27 else None
    return r.send(e,o,old,a)



