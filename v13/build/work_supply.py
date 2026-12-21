"""Two work queues separated by a pass. Plan a plate trip from stock in transit."""
from functools import lru_cache
@lru_cache(128)
def budget(k):
    d=k.link
    def best(x,p):
        return min(.55*(d[x,b]+d[b,p])+.72*max(d[x,b],d[b,p]) for b in k.bridge)
    return {p:3*best(k.onions[0],p)+best(k.plates[0],p)+d[p,k.goals[0]] for p in k.pots}

def supply(r,k,z,i,h,m):
    s,q,x,y,t,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    busy=[p for p,v in zip(k.pots,t) if v<=20]
    free=[p for p,v in zip(k.pots,t) if v>20]
    have=[c for c in k.bridge if c in items]
    open_=[c for c in k.bridge if c not in items]
    bowls=int(y==5)+sum(items[b]==5 for b in have)
    onions=int(y==3)+sum(items[b]==3 for b in have)
    need=sum(max(0,v-20) for v in t)
    ahead=6-need+onions-3*bowls
    d=k.dist
    times=dict(zip(k.pots,t))
    cost=budget(k)
    if x==1:
        soon= min(t)<=20 and not bowls
        due=(ahead>=[3,4,5,6][m%4] and not bowls or soon and (min(t)==0 or h<32 or need<=onions))
        if due:g=k.plates
        else:g=k.onions
        target=min(g,key=lambda o:d[o][s])
        if k.first[target][s]==5 and (not open_ or not due and (onions>=3 or onions>=need)):return 4
    else:
        if x==3 and onions>=need and y not in (5,9):
            if not bowls and min(t)<=5:
                shelf=[c for c in k.counters if c not in items and s in d[c] and c not in k.bridge]
                if shelf:return k.first[min(shelf,key=lambda c:d[c][s])][s]
            return 4
        if not open_:return 4
        if x==5 and (not busy or bowls>0) and r.carry<13:return 4
        pots=free if x==3 else busy
        def price(c):
            suffix=min((k.link[c,p]+.17*cost[p]+(3*(times[p]-21) if x==3 else .38*times[p]) for p in pots),default=0)
            trip=d[c][s]
            if m<54:return trip+.96*suffix
            if m<58:return trip+.62*suffix+.54*max(trip,d[c][q])
            nxt=k.onions[0] if x==5 or ahead<4 else k.plates[0]
            return trip+.48*k.link[c,nxt]+.85*suffix+.38*max(trip,d[c][q])
        target=min(open_,key=price)
    return k.first[target][s]
def receiver(r,k,z,i,h,m):
    s,q,x,y,t,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    busy=[p for p,v in zip(k.pots,t) if v<=20]
    free=[p for p,v in zip(k.pots,t) if v>20]
    d=k.dist;L=k.link
    times=dict(zip(k.pots,t));cost=budget(k)
    stock=[c for c in items if s in d[c]]
    bowls=[c for c in stock if items[c]==5]
    onions=[c for c in stock if items[c]==3]
    if x==9:return k.first[k.goals[0]][s]
    if x==3 and free:
        penalty,progress=[(.36,8),(.58,12),(.1,9),(.63,6)][m%4]
        def rank(g):return d[g][s]+penalty*cost[g]+progress*(times[g]-21)
        target=min(free,key=rank)
    elif x==5 and busy:
        target=min(busy,key=lambda g:max(d[g][s],times[g]+1)+.8*L[g,k.goals[0]])
        if times[target] and d[target][s]==1:return 4
    elif x!=1:
        slots=[c for c in k.counters if c not in items and s in d[c]]
        if not slots:return 4
        target=min(slots,key=lambda c:d[c][s]+2*(c in k.bridge))
    else:
        soon=bool(busy) and (not free or (min(t)<=[8,13,4,17][m%4]) or h<31 or not onions)
        if bowls and soon:
            target=min(bowls,key=lambda c:d[c][s]+min(max(times[p]-d[c][s],L[c,p])+.45*L[p,k.goals[0]]for p in busy))
        elif onions and free:
            target=min(onions,key=lambda c:d[c][s]+min(L[c,p]+.18*cost[p]+5*(times[p]-21)for p in free))
        else:
            possible=[c for c in k.bridge if c not in items]
            if not possible:return
            if not (y==3 and free or y==5 and busy):return
            target=min(possible,key=lambda c:d[c][q]+.04*d[c][s])
    return k.first[target][s]

