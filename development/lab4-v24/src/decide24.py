"""Episode-local inference for a library of trained finite-horizon responses."""
from respond24 import key24,lookup
from tracker24 import Trace
from dynamics import encode
import sense24
import numpy as np
def decision(e,z,g,books,h,style=None):
    if g<0 or g not in books:return
    entry=books[g]
    key=key24(e.k,z,e.role,entry[2]if len(entry)>2 else g)
    if key is None:return
    b=entry[:2]
    if 1<=h<64:
        a=lookup(b,key|(h<<58))
        if a is not None:return a
    return lookup(b,key)
def commit(e,act):
    e.response.reset_motion()
    e.exchange.clear()
    e.changes24=getattr(e,'changes24',0)+1
    return act
def strategy(e,obs,old,m,books,g,run):
    s=e.sense24;r=e.track24
    if g not in books:return old(e,obs)
    h=obs['remaining']
    z=r.old
    if run and (r.t<10 or r.t<r.win):return old(e,obs)
    a=decision(e,z,g,books,h)
    if run:
        if ((s.frozen>=3 and a==s.last) or s.frozen>=6 or s.clash>=4
            or (r.cycle>=4 and r.drought>=9)or r.drought>=29):
            if r.drought>=21 or r.cycle>=4:
                r.win=r.t+min(48,13+5*r.trip)
                r.trip+=1
            else:r.win=r.t+4
            return old(e,obs)
        if a is None:
            r.win=r.t+2
            return old(e,obs)
    elif a is None or (s.frozen>=2 and a==s.last) or s.frozen>=6:return old(e,obs)
    return commit(e,a)
def observe(e,o,bank):
    if not hasattr(e,'sense24'):
        e.sense24=sense24.Style(bank)
        e.track24=Trace()
    z=encode(e.k,o)
    s=e.sense24;t=e.track24
    t.watch(e.k,z,e.role,s)
    s.update(e.k,z,e.role)
    return s,t

