"""Cache ingredients, walk the third around, then load from the opposite face."""
from robust import journeys
from functools import lru_cache
@lru_cache(128)
def structure(k):
    if len(k.onions)!=1 or k.bridge:return None
    o=k.onions[0];L=k.link
    p=min(k.pots,key=lambda p:L[o,p])
    relay=[c for c in k.counters if L[o,c]+L[c,p]+2<=L[o,p]]
    return (o,p,tuple(relay)) if len(relay)>=2 else None

def direct(a,z,rem,mode):
    k=a.k;i=a.i;j=1-i
    s,q,h,v,ts,it=z[i],z[j],z[i+2],z[j+2],z[4],z[5]
    if not structure(k):return None
    o,p,relay=structure(k)
    d,F,L=k.dist,k.first,k.link
    if not hasattr(a,'prev11'):a.prev11=-1;a.still11=0;a.idle11=0;a.lastvar=None
    a.still11=a.still11+1 if a.prev11==s//4 else 0;a.prev11=s//4
    a.idle11=a.idle11+1 if a.lastvar==z[2:] else 0;a.lastvar=z[2:]
    stuck=a.still11
    loose=dict(it)
    onions=[c for c,t in it if t==3]
    stock=[c for c in onions if c in relay]
    pots=[(c,t) for c,t in zip(k.pots,ts) if t>20]
    ready=[(c,t) for c,t in zip(k.pots,ts) if t<=20]
    left=d[o][s]+1<d[p][s]
    count=len(stock)
    food=ts[k.pots.index(p)]
    supply=(food-20 if food>20 else 3)
    def go(g,wait=False):
        m=F[g][s]
        if m==5 and wait:return 4
        if m<4 and (k.moves[s][m]//4==q//4 or stuck>1):
            alt=k.detour(s,q//4,g)
            if alt>=0:return alt
            if stuck>=3:
                from cross import retreat
                return retreat(k,s,q//4)
        return m
    def clear():
        targets=[c for c in k.counters if c not in loose]
        return go(min(targets,key=lambda c:d[c][s])) if targets else 4
    if h==9:return go(min(k.goals,key=lambda c:d[c][s]))
    if h==5:
        if not ready:return clear()
        c,t=min(ready,key=lambda pt:max(d[pt[0]][s],pt[1])+.25*L[pt[0],k.goals[0]])
        return go(c,t>0)
    if h==3:
        # Keep the two best relay slots filled before walking across.
        cap=2 if mode in (4,5) else 3 if mode in (6,7) else 1
        if left and count<cap:
            free=[c for c in relay if c not in loose]
            if free:
                if mode%2==0:
                    target=min(free,key=lambda c:L[o,c]+1.55*L[c,p])
                else:target=min(free,key=lambda c:L[o,c]+.5*L[c,p])
                return go(target)
        if not pots:return clear()
        target=min(pots,key=lambda pt:d[pt[0]][s]+(pt[1]-21)*3)[0]
        return go(target)
    for c,m in it:
        if m==9:return go(c)
    if ready and v!=5 and not left:
        c,t=min(ready,key=lambda pt:pt[1])
        plates=k.plates+tuple(c for c,m in it if m==5)
        b=min(plates,key=lambda b:d[b][s]+L[b,c])
        if not pots or t<=d[b][s]+L[b,c]+5 or d[b][s]<=d[b][q] or v!=1:return go(b)
    if left:return go(o)
    if onions and pots:
        return go(min(onions,key=lambda c:d[c][s]+.75*min(L[c,g] for g,t in pots)))
    return go(o)
