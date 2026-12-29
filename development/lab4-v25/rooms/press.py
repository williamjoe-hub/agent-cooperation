"""Break position-sensitive station locks by leaving room for a second cook to begin a job."""
from collections import Counter
from functools import lru_cache
from brigade24 import WALL,BITS,face
from tureen24 import Guard as Base,retreat
from robust import journeys

@lru_cache(640)
def routes(k,s,block):
    seen={s}
    queue=[(s,4,0)]
    for pose,first,d in queue:
        for a,r in enumerate(k.moves[pose][:4]):
            if r//4==block or r in seen:continue
            seen.add(r)
            queue.append((r,a if d==0 else first,d+1))
    return tuple(queue)
class Planner(Base):
    def __init__(self,option):
        super().__init__()
        self.option=option
        self.goal=None;self.home=None;self.patience=0;self.wait_for=0
        self.turns=Counter();self.vacant=Counter();self.localtime=Counter()
        self.cool=0;self.forecast=0;self.conflicts=0
        self.occupancy=Counter();self.agents=Counter();self.used=Counter()
        self.opportunity=Counter();self.entries=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if old is None:return
        j=i^1;s,b,h,g=z[i],z[j],z[i+2],z[j+2];p=s//4;q=b//4
        a,r=old[i],old[j];y=r//4
        self.occupancy[q,g,h]+=1
        self.cool=max(0,self.cool-1)
        if q!=y:
            self.vacant[y,q]+=1
            if y==10:self.entries+=1
            self.agents[y,old[j+2],old[i+2],a,q]+=1
            self.home=None;self.patience=0
        if h!=old[i+2]:
            self.home=None;self.patience=0
            self.cool=0;self.conflicts=0;self.localtime.clear()
            self.turns.clear();self.entries=0
        self.localtime[q,g,s]+=1
        if y==10 and old[2+i]==1 and a//4 in(11,19):
            self.opportunity[a,old[j+2],q]+=1
        if self.reader.clash:self.conflicts+=1
    def walk(self,k,z,i,t,route,hold):
        s,b,h,g=z[i],z[i^1],z[2+i],z[3-i];q=b//4
        key=(q,h)
        if self.home is None:
            if self.cool:return
            choices={u for u,a,d in routes(k,s,q)}
            seq=[u for u in route if u in choices]
            if not seq:return
            self.home=seq[self.turns[key]%len(seq)]
            self.turns[key]+=1
            self.patience=hold
        self.haven=None;self.pulse=0;self.commands=()
        if s!=self.home:
            u=retreat(k,s,q,self.home)
            if u is not None:return u
            self.home=None;return
        self.patience-=1
        if self.patience<=0:
            self.home=None;self.cool=8 if self.turns[key]%2==0 else 0
        return 4
    def source(self,k,z,i,cell,end,option):
        s,b,h,g=z[i],z[i^1],z[2+i],z[3-i];q=b//4;p=s//4
        if h!=1 or q!=10 or cell!=9:return
        radius=option%5
        minimum=(12,19,27,35,46)[radius]
        wait=(6,12,21,32)[option//5%4]
        mode=option//20%6
        if self.reader.hand<minimum:return
        if self.reader.still>=5:
            if mode==0:seq=(135,132,133,96,124,205)
            elif mode==1:seq=(132,135,96,160,205)
            elif mode==2:seq=(135,96,205,132,160)
            elif mode==3:seq=(135,132,133)
            elif mode==4:seq=(205,160,132,135,81)
            else:seq=(96,135,132,210,160,81)
            if self.entries>=4 and option>=120:return
            return self.walk(k,z,i,400,seq,wait)
    def execute(self,k,z,i,end,cell):
        self.goal=cell
        if self.option and z[i]//4!=end//4:
            u=self.source(k,z,i,cell,end,self.option)
            if u is not None:return u
        return super().execute(k,z,i,end,cell)
    def act(self,k,z,i,t):
        return self.plan(k,z,i,t)

