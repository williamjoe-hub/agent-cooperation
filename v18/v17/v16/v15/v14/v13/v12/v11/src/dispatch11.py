"""Route each observed layout to one compatible response model."""
from functools import lru_cache
import loading11
import forecast11
import match11
from decision10 import kind

@lru_cache(96)
def narrow(k):
    if k.ring or k.feed or k.bridge or len(k.pots)!=2:return False
    if any(len(dist)!=len(k.moves) for dist in k.dist.values()):return False
    # One opening through a wall. Two openings in different columns indicate
    # the multiroom topology, handled separately.
    levels=[divmod(c,k.w) for c in k.floor]
    for axis in zip(*levels):
        if sum(axis.count(p)==1 for p in range(min(axis)+1,max(axis)))==1:
            return True
    return False

def supply(a,z,h,original):
    # On the split stove, the cook next to the onions has a far longer
    # delivery trip. Keep this cook available for immediate refills.
    action=original(a,z,h)
    if h<25 or a.acc<10 or min(a.scores)<.125*a.acc:return action
    k,i=a.k,a.i
    s,x,y,ts=z[i],z[i+2],z[3-i],z[4]
    d=k.dist
    source=next((c for c in k.onions if s in d[c]),None)
    if source is None or min(k.link[source,p] for p in k.pots)>3:return action
    eta=min(ts)
    a.ready11=getattr(a,'ready11',0)+1 if eta==0 else 0
    if x in (5,9):return action
    free=[p for p,t in zip(k.pots,ts) if t>20]
    if x==3:
        if not free:
            if eta==0 and a.ready11>10 and y!=5:return action
            target=k.pots[ts.index(eta)]
            move=4 if d[target][s]<=1 else k.first[target][s]
        else:
            target=min(free,key=lambda p:(ts[k.pots.index(p)]-21)*5+d[p][s])
            move=k.first[target][s]
    else:
        if (eta>20 or y==5 or y==9 and eta>0 or
                a.ready11<9 and (bool(free) or y!=3)):
            target=source
        else:
            target=next((c for c in k.plates if s in d[c]),None)
        if target is None:return action
        move=k.first[target][s]
    if move!=action:
        a.reset_motion()
        a.last=a.generic.last=move
    return move

def respond(a,z,h,original):
    k=a.k
    if not a.unseen and kind(k)==1:return supply(a,z,h,original)
    if not a.unseen and k.ring and len(k.floor)==8 and len(k.pots)==2:
        return match11.mixed(a,z,h,original,60)
    if loading11.divided(k):
        via=loading11.propose(a,z,h)
        if via is not None:return via
    elif narrow(k):
        return forecast11.action(a,z,h,original,3)
    return original(a,z,h)


