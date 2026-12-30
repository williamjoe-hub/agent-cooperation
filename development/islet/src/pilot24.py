"""Choose a joint response only while this episode supports it."""
from functools import lru_cache
import numpy as np
from dynamics import encode
import sense24
from tracker24 import Trace
import identify24
from decide24 import decision,commit

def recommend(e,k,m,net,variant=0):
    s=e.sense24;r=e.track24
    g=identify24.select(s,r,k,net,variant%3)
    if g not in (3,4,5,6):return -1
    t=r.t
    err=min(s.loss)
    if err<3 or (t<48 and err<.096*t)or sum(s.prob[:3])>.52:return -1
    if m==0 and g==5 and variant<3:return -1
    if g==6:
        if m==5 and variant<3:return -1
        if m in (4,6) and variant<3:return -1
        if t<16 or err<.134*t or r.dist[4]<.57:return -1
    if m in (4,6) and g!=6:
        if t<24 or not hasattr(r,'dist')or r.dist[4]>.12 or max(r.dist[1:4])<.40:return -1
    return g

def react(e,obs,old,books,g,m,variant=0):
    s=e.sense24;r=e.track24
    t=r.t;h=obs['remaining'];z=s.previous
    if g not in books or t<r.win:return old(e,obs)
    a=decision(e,z,g,books,h)
    if a is None:return old(e,obs)
    if (s.frozen>=3 and a==s.last)or s.frozen>=6 or s.clash>=5 or r.cycle>=5:
        r.trip+=1;r.win=t+(9 if r.trip<2 else min(42,11*r.trip))
        return old(e,obs)
    if s.quiet>=29 or r.drought>=40 or g==6 and r.drought>=24 and s.quiet>=18:
        r.win=t+29
        return old(e,obs)
    if g==6 and a==4 and s.last==4 and s.quiet>4 and z[e.role+2]!=5:
        r.win=t+8
        return old(e,obs)
    return commit(e,a)

