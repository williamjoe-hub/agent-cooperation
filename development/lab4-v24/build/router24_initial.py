"""Per-match regime controller. Only immutable board indexes and fitted policies are shared."""
from functools import lru_cache
import numpy as np
from dynamics import encode
import sense24, identify24, decide24, pilot24
import lane24, stove24, circuit24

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
    if m is None or m==8:return old(e,obs)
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
        e.model24=identify24.read(root/'identify24.npz')
    g=pilot24.recommend(e,e.k,m,e.model24)
    return s.sent(pilot24.react(e,obs,old,e.books24,g,m))

