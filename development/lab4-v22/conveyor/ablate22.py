"""Population response for kitchens with separated work surfaces."""
import numpy as np
from dynamics import encode
from flow19 import lookup
from functools import lru_cache

def eligible(k):
    return bool(k.bridge) or k.w==9 and k.pots==(22,31)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {n[1:]:(f[n],f['a'+n[1:]]) for n in f.files if n.startswith('k')}

def policy(e,obs,old,weights,mode):
    k,i=e.k,e.role
    m=3 if not k.bridge else 2 if k.w==5 else 8
    if e.response.unseen:return old(e,obs)
    g=mode%10
    if m!=3 and mode<10:g=0
    if mode==20:
        if m==8:g=0
        elif m==3:g=1
        else:g=1
    key=f'{m}_{g}_{i}'
    if key not in weights:return old(e,obs)
    z=encode(k,obs)
    card=z[2:4]+z[5]+tuple(max(20,t)for t in z[4])
    if getattr(e,'p22',None)==card:e.f22+=1
    else:e.p22,e.f22=card,0
    a=old(e,obs)
    if mode==20:
        if m==3 and z[i]//4%k.w<4:return a
        if m==2 and z[i] not in k.feed:
            r=e.response
            if r.acc<14 or min(r.scores)<.115*r.acc:return a
    if e.f22>=10 or obs['remaining']<=25:return a
    b=lookup(k,z,i,weights[key],1 if g==1 else 2)
    if b is not None and a!=b:
        e.response.reset_motion()
        e.exchange.clear()
        return b
    return a

def choose(e,obs,old,weights):
    return policy(e,obs,old,weights,1)

@lru_cache(None)
def _temp(tag):
    from pathlib import Path
    out={}
    for p in (Path(__file__).parent/'train').glob(tag+'*.data'):
        x=np.fromfile(p,dtype='u8,u4,u4')
        out[p.stem[len(tag):]]=(x['f0'].copy(),x['f1'].astype('u1'))
    return out

def experiment(e,obs,old,mode):
    return policy(e,obs,old,_temp('p'),mode)

