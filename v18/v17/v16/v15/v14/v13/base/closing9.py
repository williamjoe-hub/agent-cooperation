"""Select the earliest feasible delivery before the kitchen closes."""
from functools import lru_cache
from robust import journeys

@lru_cache(16384)
def first(k, pose, hand, ready, dishes, free, block, depth):
    if hand==9:
        return min(((len(path),path[0]) for c in k.goals for t,path in journeys(k,pose,block).get(c,())),default=(500,4))
    if hand==5:targets=ready
    elif hand==3:targets=tuple((c,0) for c in free)
    else:targets=tuple((c,0) for c in k.plates+dishes)
    next_hand={1:5,3:1,5:9}[hand]
    best=(500,4)
    for c,eta in targets:
        for t,path in journeys(k,pose,block).get(c,()):
            cost=max(eta+1,len(path))
            if cost>=best[0]:continue
            times=tuple((p,max(0,r-cost)) for p,r in ready)
            move=path[0] if len(path)>1 or not eta else 4
            tail=first(k,t,next_hand,times,dishes,(),-1,depth+1)
            best=min(best,(cost+tail[0],move))
    return best

def finish(k,z,i,h,variant=1):
    if h>(23,24,30,19)[variant-1] or k.feed or k.bridge:return None
    me,other=z[i+2],z[3-i]
    if me==9 or min(z[4])>20 or other==9 and variant==4:return None
    ready=tuple((p,t) for p,t in zip(k.pots,z[4]) if t<=20)
    if other==5 and len(ready)<=1 and me!=5:return None
    if other==5 and len(ready)>1:
        order=min(ready,key=lambda r:max(r[1]+1,k.dist[r[0]].get(z[1-i],500)))
        ready=tuple(r for r in ready if r!=order)
    dishes=tuple(c for c,v in z[5] if v==5)
    free=()
    if me==3:
        if variant==4:return None
        free=tuple(p for p,t in zip(k.pots,z[4]) if t>20)
        if not free or min(k.dist[p].get(z[i],500) for p in free)>2:
            free+=tuple(c for c in k.counters if c not in dict(z[5]))
    cost,move=first(k,z[i],me,ready,dishes,free,-1,0)
    if cost>h:return None
    if variant==2 and other==1 and me!=5:
        if first(k,z[1-i],other,ready,dishes,free,-1,0)[0]<cost:return None
    block=z[1-i]//4
    if k.moves[z[i]][move]//4==block:
        cost,move=first(k,z[i],me,ready,dishes,free,block,0)
        if cost>h:return None
    return move
