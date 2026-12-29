"""Anticipate close encounters at dead-end aisles and limit stochastic planning to the cases it helps."""
from concert26 import Member
from concerto26 import attempt
from glide26 import Watch
from wake26 import schedule,prior
from pressure26 import pockets,pressure
from recovery26 import escape
from dynamics import encode
from work13 import area
MODE=0

def danger(k,z,i,r):
    if r.t>18 or min(r.fail)>max(1,.12*r.t):return False
    x=z[i]//4;y=z[1-i]//4
    for gate,inside,depth,dist,edges,faces in pockets(k):
        if len(depth)<3 or not faces:continue
        a=0 if x in depth else dist[x]
        b=0 if y in depth else dist[y]
        if a+b<=5 and min(a,b)<=1:return True
    return False

def action(k,z,i,r,h,mode,where):
    if not hasattr(r,'stage'):
        r.stage=False
        r.rescue=0
        r.low=0
    if where==3 and pockets(k):
        if not r.stage and (mode in (1,3)or danger(k,z,i,r)):r.stage=True
        if r.stage:
            a=schedule(k,z,i,r,h,1)
            if a is not None:return a
    if not r.available():
        if r.dry>=32:return escape(k,z,i,r,h,1)
        return
    if r.t>=26 and (r.fill+r.take+r.served)*20<r.t or r.danger and r.peer_hand>=21 or r.slow>=10:
        r.rescue=70
    else:r.rescue=max(0,r.rescue-1)
    if r.t>=22 and min(r.fail)>=.23*r.t and r.served*40<r.t:
        r.low=min(24,r.low+1)
    else:r.low=max(0,r.low-1)
    if where==0:
        return escape(k,z,i,r,h,1)
    if where==1:
        a=escape(k,z,i,r,h,1)
        if a is not None:return a
        return attempt(k,z,i,r,h,0)
    if where==2:
        use=(r.low>=6 if mode in (0,1) else False)
    else:
        use=(r.stage or r.rescue or r.danger)if mode in (0,2)else (r.rescue or r.danger)
    if r.dry>=16 or r.still>=13 or getattr(r,'backup',None):
        a=escape(k,z,i,r,h,1)
        if a is not None:r.queue.clear();return a
    if use:
        a=attempt(k,z,i,r,h,0)
        if a is not None:return a
    else:r.queue.clear()
    if where==3 and r.dry>=13 and pockets(k):
        return pressure(k,z,i,r,0)
def choose(e,o,old):
    k=e.k
    where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'sluice26'):e.sluice26=Watch()
    r=e.sluice26;i=e.role;z=encode(k,o);h=o['remaining']
    r.update(k,z,i)
    a=action(k,z,i,r,h,MODE,where)
    return r.send(e,o,prior if r.stage else old,a)

