"""Per-match regime controller. Only immutable board indexes and fitted policies are shared."""
from functools import lru_cache
import numpy as np
from dynamics import encode
import sense24, identify24, decide24, pilot24
import lane24, stove24, circuit24, ferry24, lastcall24, flight24

@lru_cache(2)
def layout(path):
    with np.load(path,allow_pickle=False)as f:
        return {tuple(map(tuple,f[key].tolist())):int(key[1:]) for key in f.files if key.startswith("m")}

@lru_cache(4)
def tables(path,m):
    with np.load(path,allow_pickle=False)as f:
        result={}
        for tag in f.files:
            if not tag.startswith('k%d_'%m):continue
            g=int(tag.split('_')[1])
            result[g]=(f[tag],f['a'+tag[1:]],int(f['g'+tag[1:]]))
        return result

def control(e,obs,old):
    m=e.surface24
    if m is None or m==8:
        if not e.active and ferry24.eligible(e.k):
            return ferry24.choose(e,obs,old)
        if not e.active and e.response.unseen and not e.k.bridge:
            return lastcall24.choose(e,obs,old)
        return old(e,obs)
    root=e.root24
    if m==2:
        return old(e,obs) if e.active else circuit24.choose(e,obs,old)
    bank=sense24.load(root/'sense24.npz')
    if m in (3,9):
        if not hasattr(e,'sense24'):e.sense24=sense24.Style(bank)
        s=e.sense24
        s.update(e.k,encode(e.k,obs),e.role)
        if e.active:a=old(e,obs)
        elif m==3:a=stove24.choose(e,obs,old)
        else:
            a=lane24.choose(e,obs,old,lane24.load(root/'novel.npz'),s.prob)
        return s.sent(a)
    s,r=decide24.observe(e,obs,bank)
    if e.active:return s.sent(old(e,obs))
    if not hasattr(e,'books24'):
        e.books24=tables(root/'response24.npz',m)
        e.raw24={6:e.books24[10]} if 10 in e.books24 else {}
        e.model24=identify24.read(root/'identify24.npz')
        e.profile24=identify24.read(root/'profile24.npz')
    return s.sent(flight24.fly(e,obs,old,m))


