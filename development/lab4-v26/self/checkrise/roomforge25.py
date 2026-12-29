"""Adaptive batch size for two stoves, transient service capacity and wall handoff."""
from functools import lru_cache
from roomalloy25 import Planner as Previous,Traffic as OldTraffic
from roomsteam25 import hop
from brigade24 import BITS,WALL,SERVICE,face,events,finish
from tureen24 import extra_jobs,retreat,Guard as Guard
from roomcascade25 import MASKS
class Traffic(OldTraffic):
    def __init__(self,style):
        super().__init__(126,1)
        self.test=style;self.stage=0;self.timeout=0;self.tries=0;self.recent=0;self.gap=0
    def watch(self,k,z,i,old):
        super().watch(k,z,i,old)
        if not old:return
        if self.stage:
            self.timeout-=1
            self.gap=self.gap+1 if z[1-i]//4%9>=4 else 0
            if self.timeout<=0 or z[2+i]in(3,9) or self.gap>=3 or min(z[4])<=20:
                self.stage=0;self.gap=0;self.recent=19
        self.recent=max(0,self.recent-1)
    def staging(self,k,z,i,t,cook):
        s,b,h,g,pots,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        if not self.stage:
            if t<42 or q!=10 or h!=1 or self.recent or self.tries>=3 or min(pots)<=20:return
            if cook.reader.hand<(15,22,29,35,42)[self.test%5] or cook.reader.still<6:return
            if self.test//5%2 and self.contact>=3 and cook.reader.hand<44:return
            self.tries+=1;self.stage=1;self.timeout=99;cook.plans=None
        if self.stage==1:
            if h==1:return hop(k,s,q,61)
            self.stage=2
        if self.stage==2:
            if h==5:
                shelves=(44,41,23,1,2,45,57,26,14,53,59,58,18,27,36,39,30,21,12,4)
                for offset in range(len(shelves)):
                    target=shelves[(offset+3+self.tries-1)%len(shelves)]
                    if target not in it:
                        u=hop(k,s,q,target)
                        if u is not None:return u
                self.stage=0;return
            self.stage=3
        if h==1:
            goal=132 if q not in(38,47)else 96
            return retreat(k,s,q,goal)
    def action(self,k,z,i,t,cook):
        if self.recent==18:cook.plans=None
        if self.test<90:
            u=self.staging(k,z,i,t,cook)
            if u is not None:return u
        if self.test//10%2 and self.recent:self.flags=124
        else:self.flags=126
        return super().action(k,z,i,t,cook)
@lru_cache(85000)
def cost(k,s,h,p,q,w,n,cap,mask):
    if n<=0:return 0
    if cap==4 and mask==15:return finish(k,s,h,p,q,w,n)
    best=999
    for dt,child,c,path in events(k,s,h,p,q,w):
        if h==3 and c in BITS and (w.bit_count()>=cap or not (mask&BITS[c])):continue
        eta=dt+cost(k,*child,n-(c==17),cap,mask)
        if eta<best:best=eta
    return best
class Planner(Previous):
    def __init__(self,mode):
        super().__init__(6010)
        self.tune=Traffic(mode//10000%100)
        self.policy=mode%10000;self.cap=mode%10
        self.allowed=MASKS[mode//10%10]
        self.variant=mode//100%10
        self.horizon=mode//1000%10
        self.flow=0;self.counter=0;self.losses=0;self.transfers=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if not old:return
        if old[3-i]==1 and z[3-i]==3 and face(old[1-i])in BITS:
            self.losses+=1
        if old[2+i]==3 and z[2+i]==1 and face(old[i])in BITS:
            self.transfers+=1
        self.flow=max(0,self.flow-1)
        if self.reader.hand>=19 or self.junction>=6:
            self.flow=36
    def strategy25(self,k,z,i,t,stock):
        cap,mask=self.cap,self.allowed
        v=self.variant
        if v==1 and self.flow:cap=1
        if v==2 and (self.flow or self.plate>0 or self.feed>0):cap=1
        if v==3 and self.floor[31]+self.floor[40]>9:cap=1
        if v==4 and (self.toss or self.losses):cap=1
        if v==5 and self.feed and self.last<155:cap=1
        if v==6 and self.last<110:cap=1
        if v==7 and self.last>88:cap=1
        if v==8 and z[4][1]<=21:cap=1
        if v==9 and self.feed==0:cap=1
        return cap,mask
    def choose_job(self,k,z,i,t,stock,block):
        cap,mask=self.strategy25(k,z,i,t,stock)
        if cap==0 or (cap==1 and self.variant and self.cap!=1):
            return super().choose_job(k,z,i,t,stock,block)
        s,b,h,g,pots,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        p,q=s//4,b//4
        occupied=dict(items)
        horizon=self.horizon or 6
        count=min(horizon,max(1,t//58+1))
        if self.reserve:cap=0
        def rank(job):
            dt,child,cell,path=job
            value=dt+cost(k,*child,count-int(cell==17),cap,mask)
            if cell not in SERVICE and child[0]//4==q:
                value+=min(32,5+self.reader.still+3*self.reader.clash)
            if self.reader.clash and k.moves[s][path[0]]//4==q:value+=3
            if h==1:
                if self.stocking and min(pots)<=20 and cell==61:value+=80
                if self.stocking and cell==9 and stock:value+=10
                if cell==61 and q==52 and self.reader.still>=8:value+=9
                if cell==9 and q==10 and self.reader.still>=6 and stock:value+=8
            if h==3 and cell==6 and pots[1]>20:
                if pots[0]>21:value+=9
                if self.far>7:value+=25
            return value,dt,cell
        for fallback in(False,True):
            if fallback:block=-1;count=1
            choices=[job for job in events(k,s,h,*pots,stock,block)if not(h==3 and (job[2]in occupied or job[2]in BITS and (stock.bit_count()>=cap or not mask&BITS[job[2]])))]
            choices.extend(extra_jobs(k,s,h,*pots,stock,items))
            if not choices:continue
            while True:
                job=min(choices,key=rank);eta=rank(job)[0]
                if count==1 or eta<=t:break
                count-=1
            if eta<999 or fallback:return job[1][0],job[2]

