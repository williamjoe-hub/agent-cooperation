"""Generalize task selection on connected layouts, using only this cook's observations."""
from functools import lru_cache
from pathlib import Path
from dynamics import encode
from coral27 import family,critical
from track25 import Track
from waves26 import Coast, TIMES
from sprout25 import load
from route29 import Pilot,values
import joint29
from pilot28 import Navigator,values as projected
from transit27 import Transit
from symmetry27 import values as plain

ROOT=Path(__file__).parent
@lru_cache(10)
def weights(name):
    return load(ROOT/('coral27_'+name+'.npz'))

@lru_cache(256)
def exempt(k):
    from paths27 import skew,costs
    return skew(k) and min(a[1] for a in costs(k)[3])<8

def act(a,z,t,policy,view):
    move=a.move(z,t) if a.pick>=0 else -1
    if move>=0:return move
    x,h=a.features(z,t)
    fn=joint29.values if len(x)==1152 else values if len(x)==896 else projected if len(x)==768 else plain
    y=fn(a.k,x,h,policy,view)
    k=int(y.argmax())
    if ((a.tail>=3 and a.tail%4==3) or (a.empty>=28 and a.empty%5==3) or (a.blocked>=7 and t%5==0)):
        y[k]-=100;alt=int(y.argmax())
        if h[alt]>-40:k=alt
    a.pick=k;a.tick=t
    u=a.move(z,t)
    return u if u>=0 else 4

class Trip:
    def __init__(self,e,z,spec):
        self.w=Track();self.p=Coast()
        self.name,self.view,self.mode=spec
        cls=Navigator if self.name.startswith('lighthouse') else Transit if self.name.startswith(('saddle','violet')) else Pilot
        if self.name in ('summitpass1200',):cls=joint29.Planner
        self.actor=cls(e.k,z,e.role)
        self.closed=False
        self.at=-1
        self.policy=None
        self.last=4

    def willing(self,k,i,z,t,m,root):
        w=self.w;v=self.mode
        if t<9 or w.strong(6):return False
        bad=min(w.bad)
        if bad<max(3,.116*t):return False
        r,b,l=self.p.posterior(k,z,i,t,w,root/'coast26_class.npz')
        if v==1:return t>=21 and r<=.075 and bad>=max(4,.158*t) and l>(.86 if m==3 and critical(k) else .73)
        if v==2:return r<.085 and l>(.83 if t<20 else .63)
        if v==3:return r<.135 and l>(.61 if t<20 else .48)
        if v==4:return r<.22 and bad>=max(3,t*.141)
        if v==5:return r<.1 and l>(.68 if t<21 else .56) and t>=14
        if v==6:return r<.08 and l>(.86 if t<29 else .77) and t>=21
        return False

    def step(self,e,o,old,m):
        if self.closed:return old(e,o)
        i=e.role;k=e.k;t=int(o['step']);z=encode(k,o)
        a=self.actor
        if t:a.note(z,self.last,t)
        if self.at<0:
            w=self.w
            w.observe(k,z,i,t)
            self.p.watch(k,z,i,t,w,e.root24/'coast26_moves.npz')
            if not e.active and t in (9,11,14,21,29,41,53,68,86,108) and (self.mode!=1 or t in TIMES) and self.willing(k,i,z,t,m,e.root24):
                self.at=t
                self.policy=weights(self.name)
                a.pick=-1
            else:
                if t>=108:self.closed=True
                self.last=w.last=int(old(e,o))
                return self.last
        self.last=act(a,z,t,self.policy,self.view)
        return self.last

def play(e,o,old,config,choices):
    m=family(e.k)
    if m in choices and e.response.unseen:
        spec=choices[m]
        if m!=2 or not exempt(e.k) or spec[2] in (3,4):
            if not hasattr(e,'journey29'):e.journey29=Trip(e,encode(e.k,o),spec)
            return e.journey29.step(e,o,old,m)
    return previous(e,o,old,config)

from tides27 import play as previous

