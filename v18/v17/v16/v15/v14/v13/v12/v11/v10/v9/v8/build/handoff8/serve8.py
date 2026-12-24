"""Meeting an incoming ingredient, deciding when to pick up a plate."""
from cross import routes
from relay8 import costs
def cook(k,z,i,rem,args):
    timing,route,safety,ranking=args
    s,u,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    active=[(p,t) for p,t in zip(k.pots,ts) if t<=20]
    available=[(p,t) for p,t in zip(k.pots,ts) if t>20]
    price=costs(k)
    if h==9:return F[min(k.goals,key=lambda g:d[g][s])][s]
    if h==3 and available:
        target=min(available,key=lambda r:d[r[0]][s]+4*(r[1]-21)+ranking*price[r[0]])[0]
        return F[target][s]
    if h==5 and active:
        target=min(active,key=lambda r:max(d[r[0]][s],r[1]+1)+.3*min(L[r[0],g] for g in k.goals)+r[1]*.11)[0]
        return F[target][s]
    occ=dict(items)
    free=[b for b in k.bridge if b not in occ]
    if h!=1:
        empty=[b for b in k.counters if b not in occ and s in d[b]]
        if not empty:return 4
        return F[min(empty,key=lambda b:d[b][s]+(0 if b in k.bridge else .4))][s]
    loose=[(c,a) for c,a in items if s in d[c]]
    onion=[c for c,a in loose if a==3]
    dish=[c for c,a in loose if a==5]
    wait=False
    if available and onion:
        o=min(onion,key=lambda b:d[b][s]+min(L[b,p]+4*(t-21) for p,t in available))
    if active and dish:
        p=min(dish,key=lambda b:d[b][s]+min(L[b,p]+.25*t for p,t in active))
        delay=min(ts)-d[p][s]-min(L[p,q] for q,t in active)
        if not available or delay<=timing or rem<28:return F[p][s]
        if not onion and (delay<=timing+safety or v==5):return F[p][s]
        wait=True
    if available and onion:return F[o][s]
    if free:
        if route<0:
            b=min(free,key=lambda b:routes(k,u)[b][0])
        else:b=min(free,key=lambda b:d[b][u]+route*k.relay[b])
        return F[b][s] if F[b][s]!=5 else 4
    if wait:return F[p][s]
    return 4
