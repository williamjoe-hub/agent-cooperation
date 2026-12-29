"""Carry the belief over teammate style through pressure interventions."""
from concert26 import Member
from pressure26 import pressure,pockets
from dynamics import encode
from work13 import area
from spring25 import eligible
from clock25 import plan,CONFIG
from rivers25 import required
MODE=0

def prior(e,o):return e.prior25(o)

def schedule(k,z,i,r,h,variant):
    gate=(4,4,4,2,0,2,4,4)[variant]
    ok=eligible(r,gate)
    if variant in (1,2,7)and r.t<9 and min(r.fail)<=1 and r.short<1.55:
        ok=r.active=True
    if ok and variant!=2 and r.count>=3:r.route.clear()
    if not ok or r.count>=3:
        if pockets(k):
            a=pressure(k,z,i,r,0 if variant!=3 else 1)
            if a is not None:return a
        return
    if not r.route:
        algo=0 if variant in (0,1,2,3,4,5) else 3 if variant==6 else 2
        seq=plan(k,z,i,r.style,min(h,CONFIG[algo][0]+1),algo)
        if not seq:
            r.cool=4
            r.active=False
            if pockets(k):return pressure(k,z,i,r,0)
            return
        r.commit(k,z,i,seq,44)
    return r.route.pop()[1]
def choose(e,o,old):
    k=e.k
    if area(k)<0:return old(e,o)
    if not hasattr(e,'wake26'):e.wake26=Member()
    r=e.wake26;i=e.role;z=encode(k,o)
    r.learn(k,z,i)
    a=schedule(k,z,i,r,o['remaining'],MODE)
    return r.send(e,o,prior,a)

