"""Reserve an alternate dispenser approach when the lower passage is blocked."""
from pathlib import Path
import sys
from functools import lru_cache
D=Path(__file__).resolve().parent
sys.path.insert(1,str(D.parent/'build'))
import passage24 as mod
from dynamics import encode
import sense24
@lru_cache(2)
def book():return mod.load(D/'novel.npz')
@lru_cache(1)
def model():return sense24.load(D.parent/'build'/'sense24.npz')
class Plate:
    def __init__(self):
        self.busy=0.;self.age=0;self.ready=0
    def move(self,k,z,i,r,mode):
        if not r:return
        s,q,h,g,pots=z[i],z[1-i],z[2+i],z[3-i],z[4]
        p,b=s//4,q//4
        self.busy=.93*self.busy+(b==52)
        if min(pots)>20 or r.error()<.43 or r.n<20 or self.busy<(4 if mode<4 else 8):
            self.age=0;return
        if h not in (1,5):return
        if h==5:
            if not self.age:return
            target=k.pots[1] if pots[1]<=20 else k.pots[0]
            u=k.first[target][s]
            if u==5 and min(pots)>0:return 4
            return u
        self.age+=1
        if p==52:return k.first[61][s]
        if p==43:
            if b==52 and s%4==1 and mode in (1,4,7):return 3
            return 1
        if p==42:return 2
        if p==51:
            if b not in (52,51) and mode>=6:return 2
            return 0
        if p==50:return 2
        if p==34:return 1
        if p==33:return 1
        if p==24:return 1
        if p==25:return 1
        if p==16:return 1
        if p==15:return 1
        if p%9<=2 and mode in (2,3):return
        return k.first[61][s]

def choose(e,o,old):
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'sense24'):
        e.sense24=sense24.Style(model());e.plate=Plate()
    e.sense24.update(k,z,i)
    a=e.plate.move(k,z,i,getattr(e,'room_r24',None),type(e).mode)
    u=mod.choose(e,o,old,book(),e.sense24.prob)
    if a is not None:
        u=a;e.room_r24.sent(u)
        e.response.reset_motion();e.exchange.clear()
    return e.sense24.sent(u)
