"""Use periods of blocked supply to stage spare dishes, then cover the other side of the stove."""
from press import Planner as Prior
from tureen24 import retreat
from robust import journeys
class Planner(Prior):
    def __init__(self,opt):
        super().__init__(opt)
        self.stage=0;self.timeout=0;self.tries=0
        self.dest=None;self.recent=0;self.clear=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if not old:return
        if self.stage:
            self.timeout-=1
            self.clear=self.clear+1 if z[1-i]//4%9>=4 else 0
            if self.timeout<=0 or z[2+i]in(3,9) or self.clear>=3 or min(z[4])<=20:
                self.stage=0;self.clear=0;self.recent=19;self.plans=None
        self.recent=max(0,self.recent-1)
    def staging(self,k,z,i,t,opt):
        s,b,h,g,pots,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        if self.stage==0:
            if t<42 or q!=10 or h!=1 or self.recent or self.tries>=3 or min(pots)<=20:return
            if self.reader.hand<(15 if opt<100 else 45)or self.reader.still<6:return
            self.tries+=1
            self.stage=1;self.timeout=99;self.plans=None
        def get(target):
            choices=journeys(k,s,q).get(target,())
            if choices:return min(choices,key=lambda x:len(x[1]))[1][0]
        if self.stage==1:
            if h==1:return get(61)
            self.stage=2
        if self.stage==2:
            if h==5:
                shelves=(44,41,23,1,2,45,57,26,14,53,59,58,18,27,36,39,30,21,12,4)
                for offset in range(len(shelves)):
                    target=shelves[(offset+opt%20+self.tries-1)%len(shelves)]
                    if target not in it:
                        u=get(target)
                        if u is not None:return u
                self.stage=0;return
            self.stage=3
        mode=opt//20%5
        if self.stage==3 and h==1:
            if mode==0:goal=132
            elif mode==1:goal=135
            elif mode==2:goal=135 if q==10 else 132
            elif mode==3:goal=132 if q not in(38,47) else 96
            elif mode==4:
                self.stage=0;self.recent=25;return
            return retreat(k,s,q,goal)
    def act(self,k,z,i,t):
        if self.option>=0:
            u=self.staging(k,z,i,t,self.option)
            if u is not None:return u
        return super().plan(k,z,i,t)
    def source(self,*args):return

