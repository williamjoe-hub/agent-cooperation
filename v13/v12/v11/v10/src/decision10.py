"""Use visible supply distances to separate loading and serving duties."""
from functools import lru_cache
from robust import _view
from core import Controller

@lru_cache(64)
def kind(k):
    if k.bridge or k.feed or k.ring or len(k.pots)!=2:
        return 0
    if (len(k.onions)==len(k.plates)==len(k.goals)==2 and
            all(len(k.dist[c])==len(k.moves) for c in k.pots)):
        return 1
    if len(k.onions)==len(k.plates)==len(k.goals)==1 and len(k.floor)==35:
        width={c%k.w for c in k.floor}
        height={c//k.w for c in k.floor}
        if len(width)*len(height)==len(k.floor):
            return 2
    return 0

def nearest(k,cells,s):
    return min((c for c in cells if s in k.dist[c]),key=lambda c:k.dist[c][s],default=None)

def propose(a,z,h,action):
    if a.unseen or h<25 or a.acc<10 or min(a.scores)<.135*a.acc:
        return action
    k,i=a.k,a.i
    group=kind(k)
    if not group:return action
    if group==2:
        if a.generic.error>.285:return action
        if not hasattr(a,'early10'):
            a.early10=Controller(0,True,True,0)
            a.early10.k=k
        return a.early10.act(_view(k,z,400-h),i)
    s,q,hand,mate,timers,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if hand in (5,9):return action
    need=[(p,t)for p,t in zip(k.pots,timers)if t>20]
    if not need:return action
    if hand==3:
        # Finish the more advanced stove before dividing the supply.
        goal=min(need,key=lambda v:k.dist[v[0]][s]+5*(v[1]-21))[0]
    else:
        if min(timers)>20 or mate==5 or mate==9 and min(timers)<8:return action
        left=nearest(k,k.onions,s)
        right=nearest(k,k.onions,q)
        if left is None or right is None:return action
        faster=min(k.link[left,p] for p in k.pots)<min(k.link[right,p] for p in k.pots)
        plate=min(timers)<=(0 if faster else 10)
        sources=k.plates if plate else k.onions
        goal=nearest(k,sources+tuple(c for c,item in items if item==(5 if plate else 3)),s)
    return k.first[goal][s] if goal is not None else action

def apply(a,z,h,action):
    chosen=propose(a,z,h,action)
    if chosen!=action:
        a.bridge.clear()
        a.generic.plan.clear()
        a.generic.solo.clear()
        a.reference.plan.clear()
        a.reference.prev=None
        if hasattr(a,'chosen8'):a.chosen8.clear()
        if hasattr(a,'seq9'):a.seq9.clear()
        a.last=a.generic.last=chosen
    return chosen

