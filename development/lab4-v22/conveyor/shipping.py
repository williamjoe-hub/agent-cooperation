"""Population response on public two-room layouts with a learned handoff schedule."""
import numpy as np
from dynamics import encode
from flow19 import lookup

def eligible(k):
    return (k.w==5 and k.pots==(3,9) and k.bridge==(7,12,17)) or (
            k.w==9 and k.pots==(22,31) and not k.bridge)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {n[1:]:(f[n],f['a'+n[1:]]) for n in f.files if n.startswith('k')}

def choose(e,obs,old,weights):
    k,i=e.k,e.role
    if e.response.unseen or not eligible(k):
        return old(e,obs)
    z=encode(k,obs)
    m=2 if k.bridge else 3
    if m==3 and z[i]//4%k.w<4:
        return old(e,obs)
    key=f'{m}_1_{i}'
    if key not in weights:
        return old(e,obs)
    # Track actual kitchen progress, excluding countdown-only changes.
    card=z[2:4]+z[5]+tuple(max(20,t) for t in z[4])
    if getattr(e,'p22',None)==card:e.f22+=1
    else:e.p22,e.f22=card,0
    a=old(e,obs)
    if m==2 and z[i] not in k.feed:
        # Preserve the established cadence of a predictable supplier.
        r=e.response
        if r.acc<14 or min(r.scores)<.115*r.acc:return a
    if e.f22>=10 or obs['remaining']<=25:return a
    b=lookup(k,z,i,weights[key],1)
    if b is not None and a!=b:
        e.response.reset_motion()
        e.exchange.clear()
        return b
    return a

