"""Reach informative positions that induce the other cook to leave a passage."""
from life import Guard as Base
from brigade24 import WALL,SERVICE,face
from oxygen import accessible
from tureen24 import retreat
from robust import journeys
from collections import Counter

class Guard(Base):
    def __init__(self):
        super().__init__()
        self.check=Counter();self.node=Counter();self.changes=Counter()
        self.routes=None;self.elapsed=0;self.serve=0;self.timeaway=0
        self.escape=None;self.breaks=0;self.inv=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i];q=b//4;p=s//4
        if old:
            a=old[i];r=old[1-i];x=r//4
            if old[i+2]!=h:
                self.routes=None;self.elapsed=0;self.node.clear();self.serve=0
            if q!=x:
                self.changes[x,q]+=1
                self.routes=None;self.elapsed=0
        self.node[q,h,g,s]+=1
        self.timeaway=max(0,self.timeaway-1)
        self.inv=max(0,self.inv-1)
    def meet(self,k,z,i,cell,end,v):
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if self.timeaway:return
        if self.reader.hand<(15,21,27,35,47)[v%5]:return
        if self.reader.still<4:return
        family=v//5
        route=()
        if q in(47,48,49,50,15,40,31,22,38)and h==3:
            if family in(1,4,7):route=(40,43,112,79)
            elif family in (2,5,8):route=(40,43,76,113,82)
            else:route=(40,43,112,46)
        if family>=3 and q==16 and h==9:
            route=(81,82,154,132,124,40,103,43)
        if family>=4 and q==52 and h==1:
            route=(118,127,154,135,64,46,192,43)
        if family>=5 and q==10 and h==1 and g!=3:
            route=(205,81,99,168,210,114,193)
        if family>=7 and q==15 and h==5:
            route=(209,210,127,124,40,43)
        if not route:return
        exposure=(5,11,21)[family%3]
        if self.routes is None:
            options=accessible(k,s,q)
            possible={u for u,a,c in options}|{s}
            keep=[u for u in route if u in possible]
            if not keep:return
            self.routes=keep[self.check[q]%len(keep)]
            self.check[q]+=1
            self.elapsed=0
        self.haven=None;self.pulse=0;self.commands=()
        if s!=self.routes:
            self.elapsed+=1
            if self.elapsed>=24:self.routes=None;self.timeaway=7;return
            return retreat(k,s,q,self.routes)
        self.serve+=1
        if self.serve>=exposure:
            self.routes=None;self.serve=0
            if self.check[q]%3==0:self.timeaway=13
        return 4
    def execute(self,k,z,i,end,cell):
        if z[i]//4!=end//4 and self.branch:
            u=self.meet(k,z,i,cell,end,self.branch)
            if u is not None:return u
        return super().execute(k,z,i,end,cell)
    def plan(self,k,z,i,t,mode):
        self.branch=mode//1000
        return super().plan(k,z,i,t,mode%1000)

