"""Prevent both pots competing for an undelivered plate. Release idle transfer slots."""
from switch14 import Match
from dynamics import encode
def prompt(r,k,z,i,m):
    s,q,x,y,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if s in k.feed or x in (9,5) or y==5:return
    bridge=k.bridge
    orders=[f for f in bridge if it.get(f)==5]
    veg=[f for f in bridge if it.get(f)==3]
    if orders:return
    ready=min(t)
    d=k.dist
    def to(goals):
        if goals:return k.first[min(goals,key=lambda p:d[p][s])][s]
    if m in (1,2,4) and ready<=20 and max(t)==21 and r.held<17:
        if x==3:return 4
        if x==1 and veg:
            a=to(veg)
            if a==5:return 4
            return a
    if ready==0 and r.held>=12:
        if x==1 and veg:return to(veg)
        if x==3 and max(t)<=20:
            if m==2 and r.held<=22:return 4
            targets=[p for p in k.counters if p not in it and p not in bridge and s in d[p]]
            if r.held%16<7:return to(targets)
            return 4
        if x==3 and max(t)>20:
            return to([p for p,a in zip(k.pots,t)if a>20])
        if x==1 and not veg and r.held>22:
            loose=[p for p,v in it.items()if p not in bridge and s in d[p] and v==3]
            if loose and r.held%18<9:return to(loose)
    if r.held>=15 and min(t)>20 and x==3:
        return to([p for p,a in zip(k.pots,t)if a==min(t)])
    if m==4 and x==1 and y==1 and ready<=20 and veg and r.held>=6:
        return to(veg)
def signal(e,obs,mode,old):
    if not hasattr(e,'supply16'):e.supply16=Match()
    k,i=e.k,e.role
    r=e.supply16
    z=encode(k,obs)
    r.update(k,z,i)
    a=None
    if r.n>=10 and r.error()>.18 and obs['remaining']>24:
        a=prompt(r,k,z,i,mode)
    if a is None:
        if r.mode:e.response.reset_motion();r.mode=False
        return r.sent(old(e,obs))
    r.mode=True
    return r.sent(a)

