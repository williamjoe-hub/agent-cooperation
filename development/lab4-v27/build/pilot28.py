"""A shared motion predictor distilled across locally generated kitchens."""
import numpy as np
from pathlib import Path
from functools import lru_cache
from transit27 import Transit
from lens27 import Lens,future
from rotations28 import views

ROOT=Path(__file__).parent
@lru_cache(1)
def predictor():
    with np.load(ROOT/'act'/'lantern28.npz',allow_pickle=False)as z:
        return tuple(z[u] for u in 'AaBbCc')
class Navigator(Lens,Transit):
    def __init__(self,k,z,i):
        super().__init__(k,z,i,None)
    def features(self,z,t):
        x,h=Transit.features(self,z,t)
        seq=np.zeros(128,'f')
        for ix,r in enumerate(self.actions):seq[ix*10+r]=1
        for ix,v in enumerate(self.events):seq[100+ix*7+v]=1
        f=np.concatenate((x,seq))
        return future(f,predictor()),h
def values(k,x,h,p,method):
    order,sign,pick=views(k,method)
    A,a,B,b,C,c=p
    xx=x[order]*sign
    v=np.tanh(np.tanh(xx@A+a)@B+b)@C+c
    return h+np.take_along_axis(v[:,:18],pick,axis=1).mean(0)

def trial(e,o,old,etc):
    from tides27 import play
    from coral27 import family
    import coral27
    coral27.Transit=Navigator
    coral27.values=values
    fm=family(e.k)
    spec=(etc[1],int(etc[2]),int(etc[3]),int(etc[0]))
    return play(e,o,old,{fm:spec}if fm>=0 else {})
