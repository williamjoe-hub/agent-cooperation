"""Work around service locks by moving supplies off shelves spanning both aisles."""
from roomforge25 import Planner as Old,Traffic as OldTraffic
from roomsteam25 import hop,order,pick
from brigade24 import BITS,WALL,SERVICE,face
from tureen24 import retreat
class Traffic(OldTraffic):
    def __init__(self,opt):
        super().__init__(opt%100)
        self.bypass=opt//100%10;self.take=opt//1000%10;self.timeout25=opt//10000%10
        self.mission=None;self.life=0;self.misses=0;self.prevent=0;self.banned=0
        self.quota=0;self.freed=0;self.lastlane=700;self.fromleft=0
        self.steps=0;self.tries25=0;self.pauses=0
    def watch(self,k,z,i,old):
        super().watch(k,z,i,old)
        self.life=max(0,self.life-1);self.prevent=max(0,self.prevent-1)
        self.banned=max(0,self.banned-1);self.steps+=1
        self.pauses=max(0,self.pauses-1);self.fromleft=max(0,self.fromleft-1)
        if old and z[i+2]==3 and old[i+2]==1 and face(old[i])in BITS and old[i]//4%9<=2:
            self.fromleft=21
        if self.stage:
            self.tries25+=1
            span=(99,64,50,79,44,125,72,91,55,81)[self.timeout25]
            if self.tries25>=span:
                self.stage=0;self.tries25=0;self.recent=38
        else:self.tries25=0
        if self.mission:
            q=z[1-i]//4;p=z[i]//4
            if p%9>=4 or not self.life:
                self.mission=None;self.prevent=7
            elif q not in(47,48,49,50,40,38,31,22,13):
                self.freed+=1
                if self.freed>=2:
                    self.mission=None;self.prevent=9
            else:self.freed=0
    def staging(self,k,z,i,t,cook):
        n=self.timeout25
        s,b,h,g,ps,it=z[i],z[i^1],z[2+i],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        if self.stage and n>=1:
            if h==5:
                if n in(1,2,3,6,7):
                    cells=((41,44,23,53,59),(44,41,23,53,59),(58,41,44,23,14),(23,41,44,53,14),(41,58,23,44,53))[self.tries%5]
                    task=order(k,s,q,[x for x in cells if x not in it])
                    if task:
                        self.stage=2;return task[1]
                if n in(4,5,8,9)and self.contact>=2:
                    step=pick(k,s,q,[(x,0)for x in k.counters if x not in it and x not in BITS])
                    if step:self.stage=2;return step[1]
            if self.stage>=2 and h==1:
                if self.contact>=2 and g==3 and q in(10,11,19)and n in(2,3,4,6,7,8,9):
                    self.stage=0;self.recent=18;cook.plans=None;return
                if self.stage>=3 and n in(5,6)and self.tries25%28>=18:
                    return retreat(k,s,q,199)
                if self.stage>=3 and n in(7,8)and q in(10,11) and self.tries25%23>=14:
                    return retreat(k,s,q,171)
        return super().staging(k,z,i,t,cook)
    def dispatch(self,k,z,i,t,cook):
        s,b,h,g,ps,it=z[i],z[i^1],z[2+i],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        typ=self.bypass
        if not typ or p%9>2 or h not in(1,3):return
        walls=tuple(c for c in(21,30,12,39)if it.get(c)==3)
        if not self.mission:
            if self.prevent or t<=14:return
            if q not in(47,48,49,50,40,31,38,22,13):return
            if not walls or self.fromleft or self.own<(12,16,9,7,14,19,22,10,7,8)[typ]:return
            if q in(40,31,38,22,13)and typ<5:return
            if cook.reader.still<(4,4,4,3,6,4,6,2,2,2)[typ]:return
            if h==1 and q in(13,22,31,40) and not cook.reader.clash:return
            self.mission='drop';self.life=45;self.freed=0;self.banned=92
            self.quota+=1;self.stand=None;self.stage=0
            cook.plans=None;cook.commands=();cook.pulse=0
        if self.mission=='drop':
            if h==3:
                if not walls:self.mission='exit'
                else:
                    cells=(55,1,36,18,27,45,2)
                    if typ in(3,5,8):cells=(1,55,18,36,27,45,2)
                    task=order(k,s,q,[x for x in cells if x not in it])
                    if task:return task[1]
            if h==1:
                if walls:
                    cook.reserve=20;cook.pickup=True
                    return hop(k,s,q,walls[0])
                self.mission='exit'
        if self.mission=='exit':
            if typ in(2,3,6,8,9):
                goal=(151,113,118,79)[(self.quota-1)%4]
                if self.misses<5:
                    u=retreat(k,s,q,goal)
                    if u is not None:
                        if u==4:self.misses+=1
                        return u
            self.mission=None;self.prevent=6;self.misses=0
    def action(self,k,z,i,t,cook):
        u=self.dispatch(k,z,i,t,cook)
        if u is not None:return u
        if self.take and self.banned>=5:
            cook.reserve=max(1,cook.reserve)
        if self.take>=2:
            s,b,h,g,ps,it=z[i],z[i^1],z[2+i],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
            if q in(47,48,49,50,13,22,31,40)and p%9<=2 and cook.reader.still>=(3 if self.take>=3 else 6):
                if self.take in(3,4,5)or q in(47,48,49,50):cook.reserve=max(1,cook.reserve)
        return super().action(k,z,i,t,cook)
class Planner(Old):
    def __init__(self,mode):
        super().__init__(0)
        self.tune=Traffic(mode)

