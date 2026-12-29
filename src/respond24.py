"""Feedback controller gated by predicted response, not by opponent identity."""
from functools import lru_cache
import numpy as np
from dynamics import encode
from flow19 import compass
def key24(k,z,i,kind):
    v=0
    if len(z[5])>3:return
    for c,h in reversed(z[5]):
        if kind==10:
            if c>=82:return
            v=v*256+c+(164 if h==9 else 82 if h==5 else 0)
        else:
            if h==9 or c>=128:return
            v=v*256+c+128*(h==5)
    d=compass(k);s=d[z[i]]
    q=d[z[1-i]]if kind==4 else z[1-i]
    p=z[4]
    return (v<<34)|(s<<25)|(q<<16)|((z[i+2]//2)<<13)|((z[3-i]//2)<<10)|(p[0]<<5)|(p[1]if len(p)>1 else 23)
def lookup(book,key):
    if book is None or key is None:return
    keys,actions=book
    j=int(keys.searchsorted(np.uint64(key)))
    if j<len(keys)and int(keys[j])==key:return int(actions[j])
def select(r,mode=0):
    p=r.prob
    if r.n<10 or r.frozen>=5 or r.quiet>=33 or r.clash>=4:return -1
    rule=sum(p[:3])
    miss=min(r.loss)
    if mode==0:
        if miss<=.092*r.n or rule>.45:
            if rule>.78 and r.n>=23:return 7
            return -1
        if p[6]>=.74 and miss>.22*r.n:return 6
        if rule<.21 and p[6]<.2 and sum(p[3:6])>.78:
            return max((3,4,5),key=p.__getitem__)
    if mode==1:
        if miss<=.09*r.n or rule>.5:return 7
        if p[6]>=.45:return 6
        return max((3,4,5),key=p.__getitem__)
    return -1
def choose(e,obs,old,books,g):
    r=e.sense24
    if g<0 or g not in books:return old(e,obs)
    z=encode(e.k,obs)
    key=key24(e.k,z,e.role,g)
    a=lookup(books[g],key)
    if a is None or (r.frozen>=2 and a==r.last) or r.frozen>=6:return old(e,obs)
    e.response.reset_motion()
    e.exchange.clear()
    e.changes24=getattr(e,'changes24',0)+1
    return a

