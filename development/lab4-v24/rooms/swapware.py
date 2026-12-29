"""Leave room for service by fetching the next plate during a prolonged delivery blockage."""
from tempo import Guard as Base
from brigade24 import WALL
from robust import journeys
from tureen24 import retreat

class Guard(Base):
    def __init__(self):
        super().__init__()
        self.shuttle=None
        self.timer=0;self.rerun=0;self.pace=0;self.accomplished=0
    def watch(self,k,z,i,last):
        super().watch(k,z,i,last)
        self.timer=max(0,self.timer-1)
        self.rerun=max(0,self.rerun-1)
        if self.shuttle:
            if not self.timer or self.shuttle[0]!=z[1-i]//4:self.shuttle=None
    def race(self,k,z,i,t,v):
        s,b,h,g,pots,items=z[i],z[i^1],z[2+i],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        def route(dest):
            entries=journeys(k,s,q).get(dest,())
            if entries:return min(entries,key=lambda x:len(x[1]))[1][0]
        if self.shuttle:
            goal,spot,phase=self.shuttle
            if phase=='drop':
                if h==9:
                    if spot in items:self.shuttle=None;return
                    return route(spot)
                if h!=1:self.shuttle=None;return
                self.shuttle=(q,spot,'plate')
                phase='plate'
            if phase=='plate':
                if h==1:return route(61)
                if h!=5:self.shuttle=None;return
                self.shuttle=(q,spot,'wait')
                self.pace=(3,7,2,5,3)[v//5%5]
            if phase in ('plate','wait'):
                poses=(209,135,127,103,61)
                target=poses[v//5%5]
                if s!=target and self.timer>8:
                    move=retreat(k,s,q,target)
                    if move is not None:return move
                elif self.pace>0:
                    self.pace-=1
                    return 4
                self.shuttle=None
                self.accomplished+=1
                return
        limit=(13,19,26,38,54)[v%5]
        if h!=9 or q!=16 or self.rerun or self.reader.hand<limit or self.reader.still<5:return
        if t<17 or 9 in items.values()or len(items)>6:return
        if v>=25 and min(pots)>20:return
        checked=(26,14,35,44,23)if v//5%2==0 else(14,26,23,35,44)
        paths=journeys(k,s,q)
        options=[]
        for priority,spot in enumerate(checked):
            if spot in items:continue
            for pose,path in paths.get(spot,()):
                options.append((len(path)+priority*2,spot,path[0]))
        if not options:return
        _,spot,u=min(options)
        self.shuttle=q,spot,'drop'
        self.plans=None;self.haven=None;self.pulse=0;self.commands=()
        self.timer=32;self.rerun=57
        return u
    def plan(self,k,z,i,t,mode):
        v=mode//10000000
        if v:
            u=self.race(k,z,i,t,v)
            if u is not None:return u
        return super().plan(k,z,i,t,mode%10000000)

