"""Episode-local predictive scoring against two independently fitted behavior priors."""
from functools import lru_cache
from dynamics import step
import numpy as np
import math

@lru_cache(4)
def load(root,m):
    with np.load(root,allow_pickle=False)as f:
        return tuple(f[f'{m}_{s}'].astype('f')for s in 'AaBbCc')

def distributions(k,z,j,t,nets):
    s,q,h,v=z[j],z[j^1],z[j+2],z[3-j]
    A,a,B,b,C,c=nets
    x=a.copy()
    for p,w,l in ((s,h,0),(q,v,1)):
        cell=p//4
        x+=A[cell,l]
        x+=A[cell,2+4*l+(p%4)]
        if w==3:x+=A[cell,23]
        elif w==5:x+=A[cell,22]
        elif w==9:x+=A[cell,18]*3+A[cell,21]
    for cell,value in zip(k.pots,z[4]):
        if value>=20:
            if value!=23:x+=A[cell,16]*(23-value)
        else:
            x+=A[cell,18]*3
            if value:x+=A[cell,20]*value
            else:x+=A[cell,21]
    for cell,v in z[5]:
        x-=A[cell,11]
        if v==3:x+=A[cell,23]
        elif v==5:x+=A[cell,22]
        elif v==9:x+=A[cell,18]*3+A[cell,21]
    if t>360:x+=A[0,25]
    x=np.tanh(x)
    y=np.tanh((x[:,None,:]@B)[:,0]+b)
    logits=(y[:,None,:]@C)[:,0]+c
    p=np.exp((logits-logits.max(1,keepdims=True))*.915)
    return p/p.sum(1,keepdims=True)

def possible(k,z,next_state,i,last):
    j=i^1
    if z[j+2]!=next_state[j+2]:return (5,)
    if z[j]!=next_state[j]:return (next_state[j]%4,)
    return tuple(b for b in range(6) if step(k,z,*((b,last)if i else(last,b)))[0]==next_state)

class Bayes:
    def __init__(self):
        self.ll=[0.,0.]
        self.examples=0
        self.vote=0.
        self.mass=None
    def watch(self,k,z,y,i,own,t,model):
        if z is None:return
        moves=possible(k,z,y,i,own)
        if not moves:return
        p=distributions(k,z,i^1,t-1,model)
        v=p[:,moves].sum(axis=1)*.946+len(moves)*.009
        v=v.reshape(2,-1)
        z0,z1=v.mean(1).tolist()
        self.ll[0]+=math.log(z0)
        self.ll[1]+=math.log(z1)
        if self.mass is None:self.mass=np.zeros_like(v)
        self.mass+=np.log(v)
        self.vote+=max(-1.75,min(1.75,math.log(z1/z0)))
        self.examples+=1
    def features(self):
        if not self.examples:return [0.]*6
        n=self.examples
        x,y=self.ll
        a,b=self.mass.max(1).tolist()
        return [x/n,y/n,a/n,b/n,(y-x)/n,self.vote/n]

