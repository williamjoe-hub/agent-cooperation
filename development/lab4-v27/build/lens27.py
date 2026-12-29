"""Use predicted motion, supplies and short-term workload in the option policy."""
from pace27 import Flow,Studio
from pathlib import Path
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).parent
CUT=np.cumsum([0,6,10,4,4,4,7,7,9,9,8,6,6])
COUNTS=np.diff(CUT)
INDEX=np.repeat(np.arange(len(COUNTS)),COUNTS)
SHIFT=1./COUNTS.astype('f')[INDEX]
@lru_cache(8)
def load_forecast(m):
    with np.load(ROOT/'act'/('forecast%d.npz'%m),allow_pickle=False)as z:
        return tuple(z[k]for k in 'AaBbCc')
def future(x,p):
    A,a,B,b,C,c=p
    hidden=np.tanh(np.tanh(x@A+a)@B+b)
    y=hidden@C+c
    y-=np.maximum.reduceat(y,CUT[:-1])[INDEX]
    np.exp(y,out=y);y/=np.add.reduceat(y,CUT[:-1])[INDEX]
    x[-128:-80]=.53*hidden
    x[-80:]=(y-SHIFT)*2.1
    return x
class Lens:
    def __init__(self,k,z,i,m):
        super().__init__(k,z,i)
        self.events=[];self.actions=[];self.m27=m
    def note(self,z,a,t):
        k=self.k;x=self.prev;j=1-self.i
        prev=x[j];pos=z[j];h=x[2+j];g=z[2+j]
        if h!=g:
            c=prev//4+(-k.w,k.w,1,-1)[prev%4]
            if h==1:event=0 if g==3 else 1 if g==5 else 6
            else:event=3 if g==9 else 2 if c in k.pots else 4 if c in k.goals else 5
            self.events=[event]+self.events[:3];code=5
        else:code=4 if pos==prev else pos%4 if pos//4!=prev//4 else 6+pos%4
        self.actions=[code]+self.actions[:9]
        super().note(z,a,t)
    def features(self,z,t):
        x,h=super().features(z,t)
        seq=np.zeros(128,'f')
        for ix,r in enumerate(self.actions):seq[ix*10+r]=1
        for ix,v in enumerate(self.events):seq[100+ix*7+v]=1
        f=np.concatenate((x,seq))
        return future(f,load_forecast(self.m27)),h
class Orbit(Lens,Flow):
    pass
class Tower(Lens,Studio):
    pass

