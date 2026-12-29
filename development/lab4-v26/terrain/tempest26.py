"""Use early one-door reservations when a station is deep inside an aisle."""
from functools import lru_cache
from dynamics import encode
from work13 import area
from concert26 import Member
from concerto26 import attempt
from recovery26 import escape
from freeze26 import escape as original_escape
from pressure26 import pockets,pressure
from spring25 import eligible
from clock25 import plan,CONFIG
from weave26 import Reader,attempt as improved
from rivers25 import required
MODE=0

@lru_cache(32)
def critical(k):
    if area(k)!=3:return False
    for gate,inside,depth,dist,edges,faces in pockets(k):
        if max(faces.values(),default=0)<2:continue
        if any(c in k.pots for c in faces) and len(faces)>=2:return True
        for c in faces:
            if all(s//4 in depth for s,d in k.dist[c].items()if d==1):return True
    return False
def prior(e,o):return e.prior25(o)
def opening(k,z,i,r,h,solver):
    ready=eligible(r,4)
    if r.t<9 and min(r.fail)<=1 and r.short<1.55:
        r.active=ready=True
    if not ready or r.count>=3:
        if r.t<14 or min(r.fail)<=.10*r.t:
            return pressure(k,z,i,r,0)
        return
    if not r.route:
        seq=solver(k,z,i,r.style,min(h,155),0)
        if not seq:
            r.cool=4
            r.active=False
            return pressure(k,z,i,r,0)
        r.commit(k,z,i,seq,44)
    return r.route.pop()[1]

def collaborate(k,z,i,r,h,where,mode):
    if not r.available():
        return
    if where==0:
        return escape(k,z,i,r,h,1)
    if where==1:
        a=original_escape(k,z,i,r,h,0)
        if a is not None:return a
        return (improved if mode in (1,4) else attempt)(k,z,i,r,h,0)
    if where==3:
        if not hasattr(r,'asked'):r.asked=False
        if (r.peer_hand>=22 and r.dry>=12 or r.dry>=23 or
            r.t>=38 and (r.fill+r.take+r.served)*21<r.t or
            r.t>=34 and r.excess>.62*r.ideal+7):
            r.asked=True
        select=(mode in (0,1)or r.asked or critical(k)or r.count>=4)
    else:
        if not hasattr(r,'targeted'):r.targeted=False
        if r.t>=27 and min(r.fail)>.245*r.t and (r.plate==0 or r.served*40<r.t):
            r.targeted=True
        select=r.targeted and mode not in (2,4)
    if not select:
        r.queue.clear()
        return escape(k,z,i,r,h,1)
    a=original_escape(k,z,i,r,h,0)
    if a is not None:return a
    return (improved if mode in (1,3,4) else attempt)(k,z,i,r,h,0)

def choose(e,o,old,solver=plan):
    k=e.k
    where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'tempest26'):e.tempest26=Reader()if MODE in (1,3,4)else Member()
    r=e.tempest26;i=e.role;z=encode(k,o);h=o['remaining']
    if MODE in (1,3,4):r.update(k,z,i)
    else:r.learn(k,z,i)
    active=critical(k)
    a=opening(k,z,i,r,h,solver)if active else None
    if a is None:a=collaborate(k,z,i,r,h,where,MODE)
    return r.send(e,o,prior if active else old,a)

