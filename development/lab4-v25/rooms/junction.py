"""Station traffic: leave space near the dispenser and use the other stove while a cook waits."""
from outlet import Planner as Old
from steam import pick,hop,order
from brigade24 import BITS,face
from tureen24 import retreat
from voyage import closest
class Planner(Old):
    def __init__(self,option):
        super().__init__(option//10000)
        self.stagefix=option%10;self.topfix=option//10%10
        self.cupfix=option//100%10;self.hatchfix=option//1000%10
        self.clear15=0;self.clear16=0;self.clear10=0;self.clear52=0;self.delay=0
        self.lock=0;self.blocked15=0;self.blocked52=0
        self.collision=0;self.panic=False;self.panic25=0;self.idle25=0
        self.dish=None;self.local25=0;self.frozen=0;self.stacked=0
        self.restore25=0;self.intercept=0;self.staging=0;self.motions=0
        self.rotations=0;self.hole=None;self.wing=0;self.west=0;self.using=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if old is None:return
        s,b,h,g=z[i],z[i^1],z[2+i],z[3-i];q=b//4;p=s//4
        self.blocked15=max(0,self.blocked15-1)
        self.blocked52=max(0,self.blocked52-1)
        self.clear15=self.clear15+1 if q==15 else max(0,self.clear15-2)
        self.clear16=self.clear16+1 if q==16 else max(0,self.clear16-2)
        self.clear10=self.clear10+1 if q==10 else max(0,self.clear10-1)
        self.clear52=self.clear52+1 if q==52 else max(0,self.clear52-2)
        self.rotations=self.rotations+1 if q in(10,11,19,20)else 0
        self.collision=self.collision+1 if self.reader.clash else max(0,self.collision-1)
        self.intercept=max(0,self.intercept-1)
        self.staging=max(0,self.staging-1)
        if self.stagefix and h==5 and self.reader.hand>4 and self.reader.clash:
            self.frozen+=1
        elif h!=5:self.frozen=0
        if h!=5 and self.dish:self.dish=None
        if old[i+2]!=h:self.panic=False;self.idle25=0
        if self.topfix and q==15:
            need=(6,5,8,12,7,4,8,10,15,7)[self.topfix]
            if self.clear15>=need and (h in(3,5) or z[4][0]<=20):
                if not self.blocked15:self.plans=None
                self.blocked15=(48,33,57,80,72,25,39,94,65,81)[self.topfix]
        if self.blocked15 and q not in(15,24,16):
            self.blocked15=0;self.plans=None
    def unload(self,k,z,i,t):
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4;n=self.stagefix
        if self.intercept and h==1 and q in(10,11,19)and p%9<=2 and min(ps)>20:
            if p==10:return 3 if s!=43 else 5
            if q==10 and p==19:return 0
            if q==10 and n in (3,4,7,9):return retreat(k,s,q,79)
        if not n or h!=5 or min(ps)<=20:return
        if self.dish is None:
            if not self.panic and not(self.frozen or self.reader.hand>=16 and self.rotations):
                if n not in (5,6,7,8,9)or not self.tune.stage:return
            if q not in(10,11,19,20)and not self.panic:return
            self.tune.stage=0;self.tune.recent=38;self.tune.stand=None
            self.tune.pause=10;self.intercept=25;self.plans=None
            self.panic=True
            if n==1:cells=(27,18,36,55,1)
            elif n==2:cells=(55,36,27,18,1)
            elif n==3:cells=(21,18,27,36,55)
            elif n==4:cells=(18,27,36,55,21)
            elif n==5:cells=(41,44,23,59,14)
            elif n==6:cells=(44,41,23,59,14)
            elif n==7:cells=(58,41,23,44,53)
            elif n==8:cells=(23,41,44,53,59)
            else:cells=(27,18,55,36,1)
            slot=order(k,s,q,[c for c in cells if c not in it])
            if slot:self.dish=slot[0]
        if self.dish and self.dish not in it:
            self.idle25+=1
            if self.idle25<=22:return hop(k,s,q,self.dish)
            self.dish=None;self.idle25=0
    def alternate(self,k,z,i,t):
        if not self.blocked15:return
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5]);q=b//4
        if h==5 and ps[0]<=20<ps[1]:
            if self.topfix in(6,7,8) and self.reader.hand<18:return
            cells=(41,44,53,23,59,35,14)if self.topfix%2 else (7,26,35,44,41,53,23)
            slot=order(k,s,q,[c for c in cells if c not in it])
            if slot:
                self.tune.stand=None;self.plans=None
                return slot[1]
        if h==3 and ps[1]>20 and (ps[0]>20 or self.topfix in(4,5,9)):
            if s//4%9<=2 and not self.plans:return
            jobs=closest(k,s,q,[32])
            if jobs:
                self.plans=None
                return self.execute(k,z,i,*jobs)
    def choose_job(self,k,z,i,t,stock,block):
        if self.blocked15:
            upper,center=z[4]
            if center>20 and z[2+i]==1 and upper<=20:
                jobs=closest(k,z[i],block,[9]+[c for c,x in z[5]if x==3])
                if jobs:return jobs
            if center<=20 and z[2+i]==5:
                jobs=closest(k,z[i],block,[32])
                if jobs:return jobs
        return super().choose_job(k,z,i,t,stock,block)
    def act(self,k,z,i,t):
        if self.stagefix:
            u=self.unload(k,z,i,t)
            if u is not None:return u
        if self.topfix:
            u=self.alternate(k,z,i,t)
            if u is not None:return u
        return super().act(k,z,i,t)

