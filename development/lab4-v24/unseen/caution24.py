"""Hysteresis to distinguish a learned policy from an exact work rule."""
import freight24 as f
import station24
from work13 import enact
from dynamics import encode
MODE=0

class History(f.History):
    def see(self,k,z,i,relay):
        prior=self.active
        super().see(k,z,i,relay)
        if self.n<2:return
        gate,minev,threshold,short,off=[(24,2,.07,1.25,.145),
            (33,3,.07,1.25,.13),(43,3,.07,1.3,.12),(28,2,.09,1.2,.14),
            (54,4,.08,1.3,.12),(55,4,.075,1.3,.13),
            (24,2,.075,1.3,.13),(40,3,.075,1.3,.13)][MODE]
        if not prior:
            self.active=(self.n>=gate and self.events>=minev and min(self.err)<=threshold*self.n and self.short<short)
        else:
            self.active=not(min(self.err)>off*self.n or self.short>2.5)
        if MODE>=5 and relay and self.n>=12 and self.events>=1 and min(self.err)<=.09*self.n and self.short<1.3:self.active=True

def attempt(k,z,i,r,h):
    return f.attempt(k,z,i,r,h)

def choose(e,obs,old):
    if not f.kind(e.k):return station24.choose(e,obs,old)
    if not hasattr(e,'caution24'):e.caution24=History()
    r=e.caution24
    a=f.attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=station24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
