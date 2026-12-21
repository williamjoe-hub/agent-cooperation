"""Use a production burst if the teammate is already on the far side."""
from one import structure
from cross import predict
from dynamics import step
from functools import lru_cache
from robust import journeys
def assign(a,z,rem,mode):
    i,k=a.i,a.k
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    shape=structure(k)
    if not shape or h not in (1,3) or rem<30:return None
    d,F,L=k.dist,k.first,k.link
    o,p,relay=shape
    left=d[o][s]+.5<d[p][s]
    if not left or d[o][q]+.5<d[p][q]:return None
    loose=dict(it)
    count=sum(loose.get(c)==3 for c in relay)
    if mode>=12 and getattr(a,'last_state',None):
        old=a.last_state
    # Stop offering if not taken in time.
    if not hasattr(a,'hold11'):a.hold11=0;a.past11=None
    now=(v,ts)
    a.hold11=a.hold11+1 if now==a.past11 else 0;a.past11=now
    if a.hold11>=17 or getattr(a,'disable11',False):
        a.disable11=True;return None
    free=[c for c in relay if c not in loose]
    if not free:return None
    food=ts[k.pots.index(p)]
    need=food-20 if food>20 else 0
    if mode<=11:limit=2
    elif mode<=13:limit=2 if need else 0
    else:limit=min(2,max(0,need-(v==3))) if need else 2 if v in (5,9) else 0
    if not need and h==1 and mode in (12,13):return None
    if h==1:
        if count>=limit:return None if mode>=12 else 4
        return F[o][s]
    if count>=limit:return 4 if mode<=11 else None
    if mode%2:
        dest=min(free,key=lambda c:L[o,c]+1.25*L[c,p])
    else:dest=min(free,key=lambda c:L[o,c]+.35*L[c,p])
    return F[dest][s]

def track(a,z,act):
    g=a.generic;i=a.i;j=1-i
    g.observe(z)
    if a.prev is not None:
        a.acc=.992*a.acc+1
        for m in range(3):
            b=predict(a.k,a.prev,j,m)
            u,_=step(a.k,a.prev,*((b,a.last) if i else (a.last,b)))
            a.scores[m]=.992*a.scores[m]+int(z[j]!=u[j] or z[2+j]!=u[2+j])
    a.prev=z
    a.last=g.last=act
    g.plan.clear();g.solo.clear();a.reference.prev=None;a.reference.plan.clear();a.bridge.clear()
    a.fired=getattr(a,'fired',0)+1
    return act
def run(a,z,rem,mode,prior):
    if mode>=16:
        from avoid import fix
        return fix(a,z,rem,mode,prior)
    act=assign(a,z,rem,mode)
    if act is not None:return track(a,z,act)
    return prior(a,z,rem)
