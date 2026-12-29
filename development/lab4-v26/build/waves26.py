"""Early response profiles for connected procedural kitchens. Distances and events depend on this episode alone."""
import numpy as np
from arrival25 import Arrival,predict,bank
from option25 import paths,FAR
from work13 import area
from mimic26 import Tone
TIMES=(9,14,21,29,41,53,68,86,108,132,159,200,249)
class Coast:
    def __init__(self):
        self.a=Arrival()
        self.v=Tone()
        self.movements=[0]*16
        self.partners=[0]*6
        self.cancels=0;self.prev=-1
    def watch(self,k,z,i,t,w,moves):
        if t>249:return
        self.a.watch(k,z,i,t,w.last)
        if not t:return
        if moves is not None:self.v.note(k,z,i,t,w,moves)
        old=w.before;j=1-i;u=old[j];s=z[j];g=old[j+2];h=z[j+2]
        src=u//4;pos=s//4;x=src+(-k.w,k.w,1,-1)[u%4]
        if g==1:goals=(*k.onions,*k.plates,*[c for c,h in old[5]])
        elif g==3:goals=tuple(c for c,timer in zip(k.pots,old[4])if timer>20)
        elif g==5:goals=tuple(c for c,timer in zip(k.pots,old[4])if timer<=20)
        else:goals=k.goals
        action=g!=h
        p=paths(k,u);q=paths(k,s)
        valid=x in goals
        best=min((p[c].d for c in goals if c in p),default=80)
        new=min((q[c].d for c in goals if c in q),default=80)
        honest=action and valid
        good=any(c in q and q[c].d<p[c].d for c in goals)
        contact=any(v//4==old[i]//4 for v in k.moves[u][:4])
        close=any(v//4==z[i]//4 for v in k.moves[s][:4])
        delayed=valid and g==5 and min(old[4])>0
        flags=(valid,honest,valid and not action and not delayed,valid and not delayed and u==s and not action,action and not valid,
             action and x in k.counters,not goals,good,new<best,new>best,not contact and u==s and not action and not delayed,
             src!=pos and pos==self.prev,src!=pos and not good,not contact and new>best,close and not contact,contact and not close)
        for n,y in enumerate(flags):self.movements[n]+=int(bool(y))
        if src!=pos:self.prev=src
    def feature(self,k,z,i,t,w):
        f=self.a.features(k,z,i,t,-1)
        f.extend(self.v.average())
        f.extend(x/t for x in self.movements)
        f.extend(x>0 for x in self.movements)
        f.extend((w.silent/t,w.dry/t,min(w.bad)/t,max(w.ll)/t*.24,w.moved/t,w.jams/t,w.strong(7),w.other(6)))
        f.extend(area(k)==j for j in range(4))
        f.extend(len(k.floor)/50. for _ in range(1))
        return np.asarray(f,'f')
    def posterior(self,k,z,i,t,w,weights):
        return predict(self.feature(k,z,i,t,w),bank(weights))

