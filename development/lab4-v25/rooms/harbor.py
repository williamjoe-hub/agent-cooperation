"""Recovery at a full stove or an occupied plate dispenser."""
from fork import Planner as Previous
from steam import pick,hop,order
from brigade24 import BITS,face
from tureen24 import retreat
from voyage import closest
class Planner(Previous):
    def __init__(self,opt):
        super().__init__(3004)
        self.desk=opt%10;self.alley=opt//10%10;self.upperfix=opt//100%10
        self.rescue=opt//1000%10;self.meter=0;self.recovery=0;self.fallen=0
        self.round=0;self.visit25=0;self.loiter=0;self.quench=0;self.anchor25=None
        self.used=0;self.breaks=0;self.jiggle=0;self.tries=0
        self.fill25=0;self.no_upper=0;self.reserved=0;self.top_wait=0
        self.pause25=0;self.place=None;self.cup25=0
        self.clock=0;self.trip=0;self.week=0;self.site25=None;self.dwell=0
        self.trapped=0;self.yields=0;self.yield25=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z, i,last)
        if old is None:return
        self.clock+=1
        s,b,h,g=z[i],z[i^1],z[2+i],z[3-i]
        p=s//4;q=b//4
        self.no_upper=max(0,self.no_upper-1)
        self.recovery=max(0,self.recovery-1)
        self.pause25=max(0,self.pause25-1)
        self.quench=max(0,self.quench-1)
        if q==52 and g==9:
            self.meter+=1
            self.recovery=27
            if self.meter==4:self.breaks+=1
        elif q!=52:
            self.meter=max(0,self.meter-2)
            if q not in(43,51):
                self.anchor25=None;self.used=0;self.visit25=0
        if q==10 and g==9:self.fallen+=1
        else:self.fallen=max(0,self.fallen-1)
        self.trip=self.trip+1 if q in(48,49)and p%9<=2 and h==3 else max(0,self.trip-2)
        if h==5 and z[4][0]==0 and q==15:self.top_wait+=1
        else:self.top_wait=max(0,self.top_wait-1)
        if self.upperfix and self.top_wait>=(12,8,14,21,28,18,12,24,18,31)[self.upperfix]:
            self.no_upper=(46,44,45,65,74,88,62,88,99,112)[self.upperfix]
        if self.no_upper and q not in(15,24,16):self.no_upper=0;self.plans=None
    def detour(self,k,z,i,t):
        n=self.desk;q=z[1-i]//4;g=z[3-i];h=z[i+2];s=z[i]
        if not n:return
        if self.fallen>=4 and g==9 and q==10 and h==1:
            self.tune.stage=0;self.tune.stand=None;self.tune.recent=14
            return retreat(k,s,q,127 if self.fallen%44<26 else 124)
        if q!=52 or self.meter<3 or g!=9 and not self.recovery:return
        if self.quench:return
        if n in(1,2,3,4,5,6,7,8,9):
            route=(205,64,153,194,118,127,102,160,79)
            if n==2:route=(153,117,205,206,64,102,79)
            if n==3:route=(194,205,64,40,153,117,132)
            if n==4:route=(64,205,132,127,153,40)
            if n==5:route=(205,206,64,138,153,40)
            if n==6:route=(153,194,117,205,138,64)
            if n==7:route=(127,132,138,153,194,205,206,64)
            if n==8:route=(138,194,205,206,132,127,64,153)
            if n==9:route=(64,205,153,138,40,127)
            upper,lower=z[4];it=dict(z[5])
            if min(upper,lower)>20 and h==3:return
            if self.used>=3 and max(upper,lower)>21:
                self.used=0;self.quench=22;return
            if n>=4 and not it and h==1 and max(upper,lower)<=21 and self.used>=2 and not self.place:
                if self.loiter%3==0:self.place=(30,21,12)[self.loiter%3]
            if self.place:
                if h==1 and self.place not in it:return hop(k,s,q,9)
                if h==3 and self.place not in it:return hop(k,s,q,self.place)
                self.place=None
            if n>=5 and h==1 and self.used>=1 and it:
                step=pick(k,s,q,[(x,0)for x,v in it.items()if v==3])
                if step:return step[1]
            if n>=7 and min(upper,lower)<=20 and max(upper,lower)>21 and not it:
                if h==1:return hop(k,s,q,9)
                if h==3:return hop(k,s,q,6 if upper>20 else 32)
            goal=route[self.loiter%len(route)]
            if self.anchor25!=goal:self.anchor25=goal;self.visit25=0
            if s==goal:
                self.visit25+=1
                if self.visit25>=(4,7,7,9,11,6,10,8,7,5)[n]:
                    self.loiter+=1;self.used+=1;self.visit25=0
                return 4
            u=retreat(k,s,q,goal)
            if u is None:self.loiter+=1
            return u
    def stationary_lane(self,k,z,i,t):
        n=self.alley
        if not n:return
        p=z[i]//4;q=z[1-i]//4;h=z[i+2];g=z[3-i];s=z[i]
        if p in (13,22)and q in (22,31,40) and self.reader.hand>=26 and self.reader.still>=3:
            goal=55
            if self.dwell<13:
                u=retreat(k,s,q,goal)
                if u==4:self.dwell+=1
                return u
            self.dwell=0
        if self.trip<(12,13,18,23,16,12,19,17,18,12)[n]:return
        if h==3 and p%9<=2 and q in(48,49):
            goals=((118,82,79),(82,79,118),(79,118,82),(151,82,118),(118,79,82))[n%5]
            target=goals[self.week%3]
            if self.dwell<(11,7,5,9,12,4,6,6,12,5)[n]:
                u=retreat(k,s,q,target)
                if u==4:self.dwell+=1
                return u
            self.week+=1;self.dwell=0;self.trip=0
    def bypass_top(self,k,z,i,t):
        p=z[i]//4;q=z[1-i]//4;h=z[i+2];g=z[3-i];s=z[i]
        if not self.no_upper:return
        if z[4][1]<=20:return
        if h==5:
            it=dict(z[5]);cells=(41,44,23,53,59,7,26,35)if self.upperfix<6 else(7,26,35,41,44,23,53,59)
            step=order(k,s,q,[x for x in cells if x not in it])
            if step:self.plans=None;return step[1]
        if h==3:
            dest=closest(k,s,q,[32])
            if dest:return self.execute(k,z,i,*dest)
        if h==1:
            options=[9]+[x for x,y in z[5]if y==3]
            dest=closest(k,s,q,options)
            if dest:
                self.reserve=17
                return self.execute(k,z,i,*dest)
    def act(self,k,z,i,t):
        for action in(self.detour,self.stationary_lane,self.bypass_top):
            u=action(k,z,i,t)
            if u is not None:return u
        return super().act(k,z,i,t)

