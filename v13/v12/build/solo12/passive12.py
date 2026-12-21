"""Use a solo path when the partner no longer performs useful interactions.

The partner's current tile is blocked when computing a delivery route.
An unexpected change to the held item, a stove or a shelf cancels the route.
"""
from functools import lru_cache
from cross import predict
from dynamics import step
from robust import alone

@lru_cache(128)
def terrain(k):
    if k.bridge or k.ring or k.feed or len(k.pots) != 2:
        return None
    if any(len(d)!=len(k.moves) for d in k.dist.values()):
        return None
    axes=zip(*(divmod(c,k.w) for c in k.floor))
    doors=max(sum(axis.count(t)==1 for t in range(min(axis)+1,max(axis))) for axis in axes)
    return doors

def track(a,z,move):
    g,i,k=a.generic,a.i,a.k
    g.observe(z)
    j=1-i
    if a.prev is not None:
        a.acc=.992*a.acc+1
        for m in range(3):
            b=predict(k,a.prev,j,m)
            u,_=step(k,a.prev,*((b,a.last) if i else (a.last,b)))
            a.scores[m]=.992*a.scores[m]+int(z[j]!=u[j] or z[j+2]!=u[j+2])
    a.prev=z
    a.last=g.last=move
    g.plan.clear()
    g.solo.clear()
    a.bridge.clear()
    a.reference.prev=None
    a.reference.plan.clear()
    if hasattr(a,'chosen8'):
        a.chosen8.clear()
    return move

def propose(a,z,h):
    k,i=a.k,a.i
    doors=terrain(k)
    if doors is None:return None
    j=1-i
    old=getattr(a,'observed12',None)
    a.observed12=z
    if old is None:
        a.turns12=a.events12=a.stationary12=a.idle12=0
        a.solopath12=[]
        return None
    a.turns12=.985*a.turns12+1
    a.events12=.985*a.events12+int(z[j+2]!=old[j+2])
    a.stationary12=a.stationary12+1 if z[j]//4==old[j]//4 else 0
    a.idle12=a.idle12+1 if z[j+2]==old[j+2] else 0
    rare=a.events12/a.turns12
    if doors==1 and not a.unseen:
        pause=a.idle12>=18 and (rare<.1 or a.stationary12>=13)
        erratic=a.turns12>=20 and rare<.09 and min(a.scores)>.31*a.acc
    else:
        pause=a.idle12>=23 and (rare<.05 or a.stationary12>=15)
        erratic=a.turns12>=25 and rare<.042 and min(a.scores)>.32*a.acc
    plan=a.solopath12
    if not (pause or erratic):
        plan.clear()
        return None
    key=(z[i],z[2+i],z[4],z[5])
    if plan and plan[-1][0]!=key:plan.clear()
    tile=z[j]//4
    if not plan:
        moves=alone(k,tile,key,min(h,145))
        u=z
        for move in moves[:30]:
            plan.append(((u[i],u[2+i],u[4],u[5]),move))
            if k.moves[u[i]][move]//4==tile:break
            u,_=step(k,u,*((4,move) if i else(move,4)))
        plan.reverse()
    if not plan:return None
    move=plan.pop()[1]
    if k.moves[z[i]][move]//4==tile:plan.clear()
    return track(a,z,move)

