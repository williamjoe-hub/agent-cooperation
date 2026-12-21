"""Commit to one side of a shared counter only while a teammate takes supplies."""
from functools import lru_cache
@lru_cache(256)
def shelves(k,s,mode):
    L=k.link
    good=[]
    for b in k.counters:
        for o in k.onions:
            for p in k.pots:
                d=L[o,p]-L[o,b]-L[b,p]
                if d<-1:continue
                bias=(1.5,.45,0,1)[mode%4]
                rank=L[o,b]+bias*L[b,p]
                good.append((rank,b))
    return tuple(dict.fromkeys(b for v,b in sorted(good)))
def choose(actor,z,rem,mode):
    k=actor.k;i=actor.i;j=1-i
    s=z[i];q=z[j];h=z[i+2];g=z[j+2];ts=z[4]
    if not hasattr(actor,'laststock'):
        actor.laststock=0;actor.supplying=False;actor.waiting=0;actor.banned=0
    t=400-rem
    stored=sum(v==3 for c,v in z[5])
    if stored<actor.laststock:actor.waiting=t
    if stored>actor.laststock and not actor.laststock:actor.waiting=t
    actor.laststock=stored
    if not actor.supplying:
        if t<actor.banned or h not in (1,3) or min(actor.scores)<.165*max(12,actor.acc) or rem<35:return None
        if min(k.dist[o][s] for o in k.onions)>min(k.dist[o][q] for o in k.onions)-2:return None
        if stored or max(ts)<=20:return None
        actor.supplying=True
        actor.waiting=t
    limit=1 if mode<44 else 2
    if rem<23 or stored and t-actor.waiting>(22 if mode%2 else 36) or h not in (1,3):
        actor.supplying=False;actor.banned=t+36
        return None
    b=shelves(k,0,mode)
    if not b:return None
    if min(k.dist[o][q] for o in k.onions)<=2 and g in (1,3):
        actor.supplying=False;actor.banned=t+20
        return None
    if h==1:
        target=min(k.onions,key=lambda o:k.dist[o][s])
    else:
        if stored>=limit:
            if not k.ring:return 4
            target=min(k.onions,key=lambda o:k.dist[o][s])
            if k.dist[target][s]<=2:return 4
        else:
            target=next((c for c in b if c not in dict(z[5])),None)
            if target is None:return 4
    return k.first[target][s]
