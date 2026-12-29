"""Select a recovery method from the visible layout and recent behaviour."""
from decision10 import kind
import route12
import passive12
import loading11
import adaptive12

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
    if not a.unseen and kind(a.k)==1:
        return supply(a,z,h,original)
    if a.k.ring:
        return route12.recover(a,z,h,original)
    via=passive12.propose(a,z,h)
    if via is not None:return via
    if loading11.divided(a.k):
        via=loading11.propose(a,z,h)
        if via is not None:return via
    baseline=original(a,z,h)
    if not a.unseen:return baseline
    action=adaptive12.apply(a,z,h,baseline,3)
    if action is None or action==baseline:return baseline
    a.last=a.generic.last=action
    a.bridge.clear()
    a.generic.plan.clear()
    a.generic.solo.clear()
    a.reference.prev=None
    a.reference.plan.clear()
    return action
