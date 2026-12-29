"""Clear the pass-through counter during a sustained aisle or plate blockage."""
from swapware import Guard as Prior
from brigade24 import WALL
from robust import journeys
from tureen24 import retreat
from collections import Counter

class Guard(Prior):
    def __init__(self):
        super().__init__()
        self.rotor=None;self.budget=0;self.board=0
        self.rotate=Counter();self.holdpose=0
        self.standby=0
    def watch(self,k,z,i,last):
        super().watch(k,z,i,last)
        self.budget=max(0,self.budget-1)
        self.board=max(0,self.board-1)
        if self.rotor and (not self.budget or self.rotor[0]!=z[1-i]//4):
            self.rotor=None
            self.holdpose=0
    def rearrange(self,k,z,i,t,variant):
        s,b,h,g,pots,items=z[i],z[i^1],z[i+2],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        limit=(18,25,34,45,58)[variant%5]
        kind=variant//5
        if self.rotor is None:
            if self.board or t<18 or self.reader.hand<limit or self.reader.still<6:return
            transfer=q in(47,48,49,50)and h==3 and p%9<=2 and kind not in (2,5)
            serving=q==52 and h==1 and min(pots)<=20 and kind not in(0,3)
            upper=q==15 and h==3 and pots[1]<=20 and kind>=4
            if not(transfer or serving or upper):return
            shelves=[x for x in WALL if items.get(x)==3]
            if not shelves and not upper:return
            paths=journeys(k,s,q)
            if not upper:
                options=[]
                for x in shelves:
                    for pose,path in paths.get(x,()):
                        if transfer and pose//4!=x-1:continue
                        score=(len(path),x)
                        if kind in (0,1,2):score=(x not in(21,30),*score)
                        if kind in (3,4,5):score=(abs(x-30),*score)
                        if kind>=6:score=(abs(x-21),*score)
                        options.append((score,x))
                if not options:return
                slot=min(options)[1]
            else:slot=61
            side=None
            if h==3:
                choices=[]
                for x in k.counters:
                    if x in WALL or x in items:continue
                    for pose,path in paths.get(x,()):
                        value=len(path)
                        if transfer:
                            value+=abs(pose//4//9-slot//9)
                            if x in(18,27,36):value-=2
                        if upper and x in(26,35,44,53):value-=1
                        choices.append((value,x))
                if not choices:return
                side=min(choices)[1]
            phase=0 if h==3 else 1
            self.rotor=(q,phase,slot,side)
            self.rotate[q]+=1
            self.board=42
            self.budget=30
            self.plans=None;self.haven=None;self.pulse=0;self.commands=()
            self.holdpose=0
        place,phase,slot,side=self.rotor
        def get(x):
            opts=journeys(k,s,q).get(x,())
            if opts:return min(opts,key=lambda u:len(u[1]))[1][0]
        if phase==0:
            if h==3:
                if side in items:self.rotor=None;return
                return get(side)
            if h!=1:self.rotor=None;return
            self.rotor=q,1,slot,side
            phase=1
        if phase==1:
            if h==1:
                if slot!=61 and items.get(slot)!=3:self.rotor=None;return
                return get(slot)
            if h!=3:self.rotor=None;return
            self.reserve=24
            self.rotor=q,2,slot,side
        if h!=3:self.rotor=None;return
        if q==52:
            # Walk toward the center station. If no stove has space, place
            # the onion on a reachable spare counter and resume normal work.
            if self.holdpose==0 and s//4 in(13,22,31,40):
                if s//4<40:return 1
                self.holdpose=1
                return 4
            self.rotor=None
            return
        if s==40:self.holdpose+=1
        if self.holdpose>=7:
            self.rotor=None;return
        return retreat(k,s,q,40)
    def plan(self,k,z,i,t,mode):
        v=mode//1000000000
        if v:
            u=self.rearrange(k,z,i,t,v)
            if u is not None:return u
        return super().plan(k,z,i,t,mode%1000000000)

