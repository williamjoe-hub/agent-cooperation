"""Procedural layout response. Pool task preferences over relabeled coordinate frames.
Use a bounded trial and give control back if this change disrupts serving.
"""
from pathlib import Path
from functools import lru_cache
from dynamics import encode
from transit27 import Transit
from symmetry27 import values
from work13 import area
from connected26 import critical
from waves26 import Coast,TIMES
from track25 import Track
from sprout25 import load
from rescue27 import send
ROOT=Path(__file__).parent
CONFIG={2:('port',2100,0,1),3:('port',4800,1,1)}
@lru_cache(12)
def weights(name,epoch):
    return load(ROOT/'act'/name/('net%d.npz'%epoch))
@lru_cache(128)
def family(k):
    if k.bridge or len(k.pots)!=2 or len(k.plates)!=1 or len(k.goals)!=1 or len(k.onions)!=1:return -1
    return area(k)
def play_task(a,z,t,wts,method,perturb=True):
    move=a.move(z,t) if a.pick>=0 else -1
    if move>=0:return move
    x,h=a.features(z,t)
    y=values(a.k,x,h,wts,method)
    k=int(y.argmax())
    if perturb and ((a.tail>=3 and a.tail%4==3)or(a.empty>=28 and a.empty%5==3)or(a.blocked>=7 and t%5==0)):
        y[k]-=100;alt=int(y.argmax())
        if h[alt]>-40:k=alt
    a.pick=k;a.tick=t
    u=a.move(z,t)
    return u if u>=0 else 4
class Trial:
    def __init__(self,e,z,mode):
        self.w=Track();self.actor=Transit(e.k,z,e.role);self.guess=Coast()
        self.last=4;self.chose=None;self.closed=False
        self.mode=mode
    def willing(self,k,i,z,t,m,root):
        w=self.w;v=self.mode
        if t<21 or w.strong(6)or min(w.bad)<max(3,t*.125):return False
        r,b,l=self.guess.posterior(k,z,i,t,w,root/'coast26_class.npz')
        if r>.16:return False
        if v==0:return True
        if v==1:return l>.58 and (not critical(k)or l>.83)
        if v==2:return l>.75 and w.still<10 and not critical(k)
        if v==3:return l>.39 and (w.dry>=21 or w.jams>.21*t or w.nochange>=21)
        if v==4:return l>.42 and (m!=3 or not critical(k))
        if v==5:return l>.84 or l>.5 and w.dry>=20
        if v==6:return (b+l)>.61
        if v==7:return l>.5 and not critical(k)and w.jams>.12*t
        return False
    def act(self,e,o,old,spec):
        if self.closed:return old(e,o)
        k=e.k;i=e.role;t=o['step'];w=self.w;z=encode(k,o);a=self.actor
        if t:a.note(z,w.last,t)
        w.observe(k,z,i,t)
        if self.chose is None:
            self.guess.watch(k,z,i,t,w,e.root24/'coast26_moves.npz')
            if not e.active and t in TIMES and self.willing(k,i,z,t,family(k),e.root24):
                self.chose=weights(*spec[:2]);self.at=t;a.pick=-1;self.before=w.stats[0][4]+w.stats[1][4]
            elif t>=108:self.closed=True
        original=int(old(e,o))
        if not e.active and self.chose is not None:
            if (w.dry>=39 or w.pause>=10 or w.blocked>=7 or (w.dry>=24 and t-self.at>=82 and w.stats[0][4]+w.stats[1][4]==self.before))and t-self.at>=13:
                self.closed=True
            else:
                u=play_task(a,z,t,self.chose,spec[2])
                if u!=original:original=send(e,u)
        w.last=original
        return original
def play(e,o,old,config):
    if not e.response.unseen:return old(e,o)
    m=family(e.k)
    if m not in config:return old(e,o)
    spec=config[m]
    if not hasattr(e,'coral27'):e.coral27=Trial(e,encode(e.k,o),spec[3])
    return e.coral27.act(e,o,old,spec)
def trial(e,o,old,etc):
    v=int(etc[0])
    fm=family(e.k)
    spec=(etc[1],int(etc[2]),int(etc[3]),v)if len(etc)>1 else (*CONFIG.get(fm,('port',2100,0))[:3],v)
    return play(e,o,old,{fm:spec}if fm>=0 else {})

