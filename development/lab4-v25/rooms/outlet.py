"""Reserve a burner slot for active ingredient partners. Time plate trips to their loads."""
from dynamo import Planner as Parent
from voyage import closest
from robust import journeys
from brigade24 import face, BITS, WALL
from tureen24 import Guard as Solo
class Planner(Parent):
    def __init__(self,mode):
        super().__init__(0)
        self.trait=mode%10;self.policy=mode//10%10
        self.lane=mode//100%10;self.serve=mode//1000%10
        self.variant=mode//10000%10
        self.since_feed=800;self.owner=0;self.watchdog=0;self.star=0
        self.busy25=0;self.stuck=0;self.restore=0
        self.yielding=0;self.cutoff=0;self.probe=0;self.cross=0;self.last_feed=0
        self.working=0;self.held=0;self.wait25=0;self.zone=0;self.misses=0
        self.assignment=0;self.score=0;self.fast=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if old is None:return
        j=i^1;s,b,h,g=z[i],z[j],z[i+2],z[3-i];q=b//4
        self.since_feed+=1
        self.held=self.held+1 if g==old[j+2]else 0
        if old[j+2]==3 and g==1 and face(old[j])in k.pots:
            if self.since_feed<=56:self.fast+=1
            self.since_feed=0;self.working+=1;self.last_feed=face(old[j])
        if q%9==4:self.zone+=1
        if g==3:
            self.owner+=1
            if q%9>=4:self.watchdog+=1
        self.cutoff=max(0,self.cutoff-1)
        if self.ready>=8:self.cutoff=60
        if self.reader.clash>=3:self.stuck+=1
        if self.reader.hand==20:self.misses+=1
        self.busy25=max(0,self.busy25-1)
        if self.reader.still>=7 and q in(47,48,49,50,40,31,22,13):self.busy25=62
    def helper(self,k,z,i,t):
        q=z[i^1]//4;g=z[3-i];v=self.trait
        moving=g==3 and q%9>=4 and self.held<=25
        if v==0:return False
        if v==1:return self.feed>=1
        if v==2:return self.feed>=2 or self.since_feed<55
        if v==3:return self.since_feed<67
        if v==4:return self.feed>=max(1,self.last//70)
        if v==5:return self.feed>=2 and self.since_feed<73
        if v==6:return self.since_feed<70 or moving
        if v==7:return self.since_feed<86 or g==3 and self.held<17
        if v==8:return moving or self.fast>=1
        return True
    def assistant(self,k,z,i,t):
        if not self.serve or self.cutoff or t<27:return False
        q=z[1-i]//4;g=z[3-i]
        active=g in(5,9) and q%9>=5 and self.reader.still<9
        recent=self.since_sale<80
        if self.serve==1:return active
        if self.serve==2:return self.sold>=1 and active
        if self.serve==3:return recent and active
        if self.serve==4:return recent and self.sold>=2
        return active or recent
    def choose_job(self,k,z,i,t,stock,block):
        s,b,h,g,pots,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        helpful=self.assignment
        if h==1 and min(pots)<=20 and helpful and self.policy:
            take=self.policy in(1,6)or g!=5 and self.policy in(2,3,4,5)
            take|=self.policy==7 and g not in(5,9)and q%9<=4
            take|=self.policy==8 and min(pots)<=12 and g!=5
            take|=self.policy==9 and (self.pick==0 or self.since_sale>76)
            if self.policy==3 and q%9>=5 and g==1:take=False
            if self.policy==4 and self.since_sale<80:take=False
            if self.policy==5 and p%9<=2 and min(pots)>10:take=False
            if take and not self.stocking and not self.assistant(k,z,i,t):
                best=closest(k,s,block,[61]+[x for x,y in it.items()if y==5])
                if best:return best
        if h==3 and min(pots)>20 and helpful and (self.policy>=6 or self.variant):
            v=self.variant
            if self.policy>=6 and g==3 and pots[1]==21 and q%9>=4 and self.held<21:
                plan=closest(k,s,block,[6])
                if plan:return plan
            if v in(1,2,3,4,5,6,7,8,9)and p%9>=4 and pots[1]<=pots[0] and q!=31:
                if v==1 or v==2 and q%9>=5 or v==3 and q%9<=2 or v==4 and self.upper or v>=5 and g!=3:
                    plan=closest(k,s,block,[32])
                    if plan:return plan
        return super().choose_job(k,z,i,t,stock,block)
    def act(self,k,z,i,t):
        active=self.helper(k,z,i,t)
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        q=b//4
        if active!=self.assignment:self.plans=None
        self.assignment=active
        if active:
            mode=self.lane
            no_wall=mode==1 or mode==2 and g==3 or mode==3 and self.since_feed<33
            no_wall|=mode==4 and q%9>=4 or mode==5 and q%9<=2
            no_wall|=mode==6 and self.last<160 or mode==7 and self.stuck
            no_wall|=mode==8 and self.watchdog>=16 or mode==9 and self.fast
            if no_wall:self.reserve=max(1,self.reserve)
        return super().act(k,z,i,t)

