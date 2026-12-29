"""Separated-kitchen relay. Co-design pick-up points and pot assignment."""
from functools import lru_cache
DEFAULT=(5,5,2,1.0,.35,1.0,.35,.25,.15,.2,.45,.2,4., 3.,.20,.10,.18,-8.,.75,.0)
@lru_cache(256)
def routes(k):
    left=set(k.feed)
    moves=k.moves
    D=k.link
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    def composite(source,p):
        return min(max(D[source,c],D[c,p])+.25*(D[source,c]+D[c,p])for c in k.bridge)
    def lane(source,p):
        return min(k.bridge,key=lambda c:max(D[source,c],D[c,p])+.25*(D[source,c]+D[c,p]))
    workload={p:3*composite(o,p)+composite(b,p)+D[p,g] for p in k.pots}
    once={p:composite(b,p)+D[p,g]for p in k.pots}
    hand=[c for c in k.counters if c not in k.bridge and any(s not in left for s in k.dist[c])]
    return workload,once,hand

def supply(k,z,i,t,f):
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    occupied=dict(items)
    free=[x for x in k.bridge if x not in occupied]
    d,kf,D=k.dist,k.first,k.link
    plates=(v==5)+sum(c in k.bridge and a==5 for c,a in items)
    onions=(v==3)+sum(c in k.bridge and a==3 for c,a in items)
    need=sum(max(0,u-20)for u in ts)
    active=sum(u<=20 for u in ts)
    owed=6-need+onions-3*plates
    goalplate=owed>=f[0] or (active>plates and (min(ts)<=f[1] or t>=361))
    capacity=need-onions
    if h==1:
        due=goalplate and (active>plates or owed>=6)
        if not due and need==0 and plates<active:due=True
        src=b if due else o
        u=kf[src][s]
        if not due and u==5 and (onions>=f[2]+1 or capacity<=0 and v!=5):return 4
        return u
    if not free:return 4
    if h==3 and (onions>=f[2]+1 or (capacity<=0 and v not in (5,9))):
        if plates>=active or v==5:return 4
    if h==5 and not active and t<365:return 4
    trays=[(p,u)for p,u in zip(k.pots,ts)if (h==3)==(u>20)]
    total,once,hand=routes(k)
    next_src=b if h==3 and (owed+1>=f[0] or (min(ts)<=f[1]+6 and active>plates)) else o
    best=1e9;tar=free[0]
    for shelf in free:
        ds=d[shelf][s]
        dq=d[shelf][q]
        cost=f[3]*ds+f[4]*dq+f[6]*D[shelf,next_src]+f[7]*max(ds,dq)
        if trays:
            if h==3:
                dest=min(D[shelf,p]+f[8]*total[p]+f[12]*(u-21) for p,u in trays)
            else:
                dest=min(D[shelf,p]+f[9]*u+f[10]*D[p,g]for p,u in trays)
                cost+=f[11]*max(0,min(ts)-ds)
        else:dest=k.relay[shelf]
        cost+=f[5]*dest
        if cost<best:best,tar=cost,shelf
    return kf[tar][s]

def receive(k,z,i,t,f):
    s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    d,kf,D=k.dist,k.first,k.link
    total,once,hand=routes(k)
    if h==9:return kf[g][s]
    raw=[(p,u)for p,u in zip(k.pots,ts)if u>20]
    hot=[(p,u)for p,u in zip(k.pots,ts)if u<=20]
    if h==3 and raw:
        target=min(raw,key=lambda z:d[z[0]][s]+f[13]*(z[1]-21)+f[14]*total[z[0]]+f[15]*once[z[0]])[0]
        return kf[target][s]
    if h==5 and hot:
        target=min(hot,key=lambda z:max(d[z[0]][s],z[1]+1)+D[z[0],g]+f[16]*z[1])[0]
        return kf[target][s]
    stock=dict(items)
    if h!=1:
        discard=[c for c in hand if c not in stock and s in d[c]]
        if not discard:discard=[c for c in k.bridge if c not in stock]
        return kf[min(discard,key=lambda c:d[c][s])][s] if discard else 4
    candidates=[(c,a,0)for c,a in items if s in d[c] and ((a==3 and raw)or(a==5 and hot)or a==9)]
    if v in (3,5) and (v==3 and raw or v==5 and hot):
        free=[c for c in k.bridge if c not in stock]
        if free:
            c=min(free,key=lambda c:d[c][q])
            candidates.append((c,v,d[c][q]+1-i))
    if candidates:
        best=1e9;tar=None
        for c,a,ready in candidates:
            dur=max(d[c][s],ready)
            if a==3:
                dest=min(D[c,p]+f[13]*(u-21)+f[14]*total[p] for p,u in raw)
                cost=dur+dest
            elif a==5:
                cost=min(max(dur+D[c,p],u+1)+f[18]*D[p,g]+f[16]*u for p,u in hot)+f[17]
                if t>=367:cost-=35
            else:cost=-100
            if ready:cost+=f[19]
            if cost<best:best,tar=cost,c
        return kf[tar][s]
    loose=[c for c,a in items if c in k.bridge]
    if loose and (not raw and min(ts)==0 or len(loose)>=2 and not hot):
        return kf[min(loose,key=lambda c:d[c][s])][s]
    src=b if not raw or (hot and min(ts)<=4 and v!=3)else o
    free=[c for c in k.bridge if c not in stock]
    if not free:return 4
    target=min(free,key=lambda c:D[src,c]+.25*d[c][s])
    return kf[target][s] if kf[target][s]!=5 else 4
PRESETS={
'A':DEFAULT,
'B':(4,9,1,.70,.2,1.35,.25,.5,.15,.4,.55,.1,4., 5.5,.28,.18,.15,-12.,.9,.5),
'C':(5,3,2,.42,.5,1.4,.8,.2,.3,.75,.1,.1,3., 4.,.1,.1,.35,-3.,.6,1.0),
'D':(5,5,1,1.2,.1,1.45,.25,.55,.12,.55,.2,.05,3., 7.,.31,.22,.25,-5.,.6,-.5),
'E':(4,0,2,.75,.65,.9,.65,.10,.3,.70,.4,.2,4., 6.,.1,.15,.3,-7.,.85,.0)}

