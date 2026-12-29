"""Offline population response for separated supplier and cook stations."""
import numpy as np
from dynamics import encode
from flow19 import lookup

def eligible(k):
    return k.w==5 and k.pots==(3,9) and k.bridge==(7,12,17)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {n[1:]:(f[n],f['a'+n[1:]]) for n in f.files if n.startswith('k')}

def choose(e,obs,old,weights):
    k,i=e.k,e.role
    if e.response.unseen or not eligible(k):return old(e,obs)
    z=encode(k,obs)
    if z[i] not in k.feed:return old(e,obs)
    key=f'2_1_{i}'
    if key not in weights:return old(e,obs)
    # Exclude countdown-only changes from progress detection.
    card=z[2:4]+z[5]+tuple(max(20,t) for t in z[4])
    if getattr(e,'p22',None)==card:e.f22+=1
    else:e.p22,e.f22=card,0
    a=old(e,obs)
    if e.f22>=10 or obs['remaining']<=25:return a
    b=lookup(k,z,i,weights[key],1)
    if b is not None and a!=b:
        e.response.reset_motion()
        e.exchange.clear()
        return b
    return a
