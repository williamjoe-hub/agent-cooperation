"""Stage a row of transfers; adapt to the receiver's revealed behavior."""
from functools import lru_cache
from cross import transfer

@lru_cache(128)
def relay(k):
    if k.feed or not transfer(k):return ()
    best=min(k.link[o,p] for o in k.onions for p in k.pots)
    routes=[]
    for c in transfer(k):
        a=min(k.link[o,c] for o in k.onions)
        b=min(k.link[c,p] for p in k.pots)
        if a+b+2<=best:
            routes.append((a,b,c))
    return tuple(routes)

def route(actor,z,remaining,variant='source'):
    k=actor.k;i=actor.i;j=1-i;alt=actor.generic
    if not actor.special or alt.n<16 or actor.generic.error<.11 or remaining<25:return None
    slots=relay(k)
    if len(slots)<2:return None
    s,h,v,timers=z[i],z[2+i],z[2+j],z[4]
    stock=dict(z[5]);p=z[j];d=k.dist;now=400-remaining
    if h not in (1,3):return None
    if not hasattr(actor,'serving'):
        actor.serving=False;actor.rejected=False;actor.uses=0
    if actor.rejected:return None
    if not actor.serving:
        source=min(k.onions,key=lambda a:d[a][s])
        if d[source][s]>4 or d[source][p]<4: return None
        actor.source=source
        actor.serving=True
        actor.confirmed=now
        actor.staged=set()
        actor.brought=0
    changes=sum(1 for c in actor.staged if stock.get(c)!=3)
    if changes:
        actor.confirmed=now
        actor.brought+=changes
    actor.staged={c for a,b,c in slots if stock.get(c)==3}
    if now-actor.confirmed>36 or (d[actor.source][p]<=2 and actor.staged):
        actor.serving=False
        actor.rejected=True
        return None
    new=min(timers)
    cap=3 if variant!='one' else 1
    demand=sum(t-20 for t in timers if t>20)
    if h==1:
        a=k.first[actor.source][s]
        if a==5 and (len(actor.staged)>=min(cap,max(1,demand-(v==3)))):return 4
    else:
        free=[(a,b,c)for a,b,c in slots if c not in stock]
        if not free:return 4
        cell=min(free,key=lambda t:d[t[2]][s]+(.85 if variant=='source' else 1.8)*t[1])[2]
        a=k.first[cell][s]
    if a<4 and k.moves[s][a]//4==p//4:
        actor.serving=False;actor.rejected=True
        return None
    return a

