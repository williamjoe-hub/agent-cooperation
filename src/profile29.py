"""Re-check switching using reachability and actual motion in the present kitchen."""
from functools import lru_cache
from pathlib import Path
from arrival25 import predict,bank
from tempo29 import Pace
from journey29 import Trip,family,encode,exempt,previous
from waves26 import Coast
from tell26 import Tell
ROOT=Path(__file__).parent
@lru_cache(2)
def models(kind):
    return tuple(bank(ROOT/('tempo29_'+kind+str(i)+'.npz'))for i in range(3))
def vote(actor,k,z,i,t,w):
    x=actor.pace.vector(k,z,i,t,w,actor)
    nets=models('wall'if k.bridge else'floor')
    return sum(predict(x,p)for p in nets)/len(nets)
class Shore(Coast):
    def __init__(self):
        super().__init__()
        self.pace=Pace()
    def watch(self,k,z,i,t,w,moves):
        super().watch(k,z,i,t,w,moves)
        self.pace.observe(k,z,i,t,w)
class Watch(Tell):
    def __init__(self):
        super().__init__()
        self.pace=Pace()
    def update(self,k,z,i,t,w):
        super().update(k,z,i,t,w)
        self.pace.observe(k,z,i,t,w)
class Switch(Trip):
    def __init__(self,e,z,spec):
        super().__init__(e,z,spec)
        self.p=Shore()
    def willing(self,k,i,z,t,m,root):
        w=self.w;v=self.mode
        if v<7:return super().willing(k,i,z,t,m,root)
        if t<9 or w.strong(6):return False
        bad=min(w.bad)
        if bad<max(3,t*.105):return False
        r,b,l=self.p.posterior(k,z,i,t,w,root/'coast26_class.npz')
        a,h,u=vote(self.p,k,z,i,t,w)
        if v>=15:
            from peroption29 import admit
            return admit(v,t,a,u,r,l,max(w.ll))
        if v==7:return r<.18 and a<.14 and u>(.88 if t<15 else .69) and l>.35
        if v==8:return r<.25 and a<.12 and u>(.83 if t<15 else .68)
        if v==9:return r<.10 and a<.09 and l+u>(1.65 if t<21 else 1.34)
        if v==10:return t>=11 and min(r,a)<.09 and a<.32 and u>.80
        if v==11:return t>=11 and a<.075 and l+u>(1.68 if t<21 else 1.55)and max(w.ll)<-.43*t-2.
        if v==12:return t>=11 and a<.13 and u>.85 and (l>.37 or t>=29)
        if v==13:return t>=21 and max(a,r)<.08 and u+l>1.60 and bad>=max(4,.139*t)
        if v==14:return t>=14 and max(a,r)<.12 and l+u>1.50 and max(w.ll)<-.50*t-1
        return False
def play(e,o,old,config,choices):
    m=family(e.k)
    available={0: ('orca5400', 1, 14), 2: ('mangrove4400', 1, 14), 3: ('goldleaf2', 1, 14), 1: ('atoll4', 1, 14)}
    if e.response.unseen and m in available and len(e.k.pots)==2 and len(e.k.onions)==len(e.k.plates)==len(e.k.goals)==1:
        import odyssey30, strait30, wake30, wheel30
        method={0:wake30, 1:wheel30, 2:strait30, 3:odyssey30}[m]
        return method.apply_trip(e,o,old,m,available[m])
    if m in choices and e.response.unseen:
        spec=choices[m]
        if m!=2 or not exempt(e.k) or spec[2] in (3,4,8,9,11,12,14) or spec[2]>=15:
            if not hasattr(e,'journey29'):e.journey29=Switch(e,encode(e.k,o),spec)
            return e.journey29.step(e,o,old,m)
    return previous(e,o,old,config)

