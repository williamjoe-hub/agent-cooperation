"""Transform the motion code, projected station distributions and future displacement."""
from functools import lru_cache
import numpy as np
from symmetry27 import views as orientations
def transform(acts):
    # raw->transformed labels for action, short/long relative position and pot.
    dirs=np.r_[acts[14:]-14,4,5].astype('i')
    pot=np.array([1,0,3,2,4,5,6,7]if acts[3]==4 else list(range(8)),'i')
    axes=[]
    for i in (2,1):
        j=dirs[i]
        axes.append((int(j<2),1 if j in (1,2)else -1))
    return dirs,axes,pot
def convert(y,acts):
    dirs,axes,pot=transform(acts)
    def select(p,a):return np.where(a<0,-1,p[a])
    b=y.copy()
    b[:,0]=select(dirs,y[:,0]);b[:,9]=select(pot,y[:,9])
    for base,r in ((5,3),(7,4)):
        for s,(j,sign)in enumerate(axes):
            v=y[:,base+s]
            b[:,base+j]=np.where(v<0,-1,r+sign*(v-r))
    return b
def extend(order,sign,acts,raw):
    dirs,axes,pot=transform(acts)
    idx=np.arange(128,dtype='i')
    if raw:
        for j in range(10):
            for off in (10*j,10*j+6):
                idx[off:off+4]+=dirs[:4]-np.arange(4,dtype='i')
    else:
        idx[48:54]=48+dirs
        idx[108:116]=108+pot
        for start,n in ((76,7),(90,9)):
            for s,(j,m)in enumerate(axes):
                idx[start+s*n:start+s*n+n]=start+j*n+np.arange(n,dtype='i')[::m]
    return np.r_[order,640+np.argsort(idx)].astype('i'),np.r_[sign,np.ones(128,dtype=sign.dtype)],acts
@lru_cache(256)
def views(k,method,raw=False):
    forms=zip(*orientations(k,method))
    return tuple(np.ascontiguousarray(a)for a in zip(*(extend(*s,raw)for s in forms)))
