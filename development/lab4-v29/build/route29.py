"""Rotation-equivariant control with inventory-dependent teamwork statistics."""
from functools import lru_cache
import numpy as np
from history29 import Summary
from pilot28 import Navigator
from rotations28 import views

class Pilot(Summary,Navigator):
    def __init__(self,k,z,i):
        Navigator.__init__(self,k,z,i)
        self.freq=np.zeros((4,12),dtype=np.float32)
        self.recent=np.zeros((4,12),dtype=np.float32)
        self.latest=np.zeros(4,dtype=np.int32)
        self.visits29=np.zeros((2,2,4),dtype=np.float32)
        self.back=-1

@lru_cache(64)
def frames(k,method):
    order,sign,pick=views(k,method)
    index=np.broadcast_to(np.arange(896,dtype='i'),(len(order),896)).copy()
    index[:,:768]=order
    for q,row in enumerate(pick):
        if row[3]==4:
            for base in (880,888):
                index[q,base:base+2]+=4
                index[q,base+4:base+6]-=4
    mult=np.ones((len(order),896),'f')
    mult[:,:768]=sign
    return index,mult,pick
def values(k,x,h,p,method):
    order,sign,pick=frames(k,method)
    A,a,B,b,C,c=p
    xx=x[order]*sign
    val=np.tanh(np.tanh(xx@A+a)@B+b)@C+c
    return h+np.take_along_axis(val[:,:18],pick,axis=1).mean(0)

