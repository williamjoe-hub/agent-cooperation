"""Counter relay coordinated by the total number of supplies still required."""
from functools import lru_cache

@lru_cache(256)
def costs(k):
    L=k.link
    budget={}
    for p in k.pots:
        def relay(what):
            return min(max(L[b,p],L[q,b])+.25*(L[b,p]+L[q,b]) for b in k.bridge for q in what)
        budget[p]=3*relay(k.onions)+relay(k.plates)+min(L[p,g] for g in k.goals)
    return budget

def supply(k,z,i,rem,args):
    if len(args)==5:
        import chain8
        return chain8.pace(k,z,i,rem,args)
    if len(args)==7:
        import stream8
        return stream8.supply(k,z,i,rem,args)
    batch,owner,spread,limit,bias,timing=args
    s,u,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occupied=dict(items)
    free=[b for b in k.bridge if b not in occupied]
    pots=list(zip(k.pots,ts))
    # Inventory includes every shared counter and the partner's current cargo.
    dishes=sum(a==5 for b,a in items)+(v==5)
    onions=sum(a==3 for b,a in items)+(v==3)
    vacant=sum(max(t-20,0) for t in ts)
    busy=sum(t<=20 for t in ts)
    left=vacant-onions
    # batch = target onions to add while one pot is active
    if not free:return 4
    if h==1:
        plate=(busy>0 and not dishes and (left<=3-batch or min(ts)<=timing or rem<38))
        targets=k.plates if plate else k.onions
        if len(targets)>1:
            if owner==2:goal=targets[0]
            else:goal=min(targets,key=lambda p:(d[p][s]+.9*min(L[p,b]+k.relay[b] for b in free),p))
        else:goal=targets[0]
        act=F[goal][s]
        if act==5 and not plate and ((onions>=limit and left>0) or left<=0):
            return 4
        return act
    if h==3:
        if left<=0:return 4
        candidates=[(p,t) for p,t in pots if t>20]
    else:
        candidates=[(p,t) for p,t in pots if t<=20]
    if not candidates:return 4
    c=costs(k)
    def value(b):
        eta=d[b][s]
        rank=min(spread*L[b,p]+bias*c[p]+(4*(t-21) if h==3 else .4*t) for p,t in candidates)
        if owner==1:return eta+rank+.20*d[b][u]
        if owner==2 and h==3:return eta+rank+3*k.relay[b]
        return eta+rank
    goal=min(free,key=value)
    return F[goal][s]




