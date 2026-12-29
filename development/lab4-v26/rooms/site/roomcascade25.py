"""Per-cycle stove reservations, asynchronous pickup, and shelf allocation."""
from functools import lru_cache
from roomvoyage25 import Planner as Previous,closest
from brigade24 import BITS,WALL,SERVICE,face
from tureen24 import Guard as Base,extra_jobs
from robust import journeys
import roomkiln25 as kiln,roomvoyage25 as voyage
MASKS=(15,7,14,3,6,5,10,9,12,13)
@lru_cache(24576)
def supply_eta(k,s,h,stock,n,cap,mask):
    if n<=0:return 0
    best=888
    for dt,y,c,p in voyage.jobs(k,s,h,stock,n,cap):
        if h==3 and c in BITS and not BITS[c]&mask:continue
        best=min(best,dt+supply_eta(k,*y,cap,mask))
    return best
class Planner(Previous):
    def __init__(self,opt):
        super().__init__(opt)
        self.opt=opt
        self.mask=MASKS[opt//100%10]
        self.limit=1+opt//10%4;self.kind=opt%10
        self.strategy=opt//1000%10
        self.prospect=opt//10000%10
        self.safe=0;self.congested=0;self.queued=0
        self.origin=0;self.delivered=0;self.delays=0
        self.pulse25=0;self.dead=0;self.task=None
        self.adhere=False
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if not old:return
        s,b,h,g=z[i],z[i^1],z[2+i],z[3-i];q=b//4;p=s//4
        self.pulse25=max(0,self.pulse25-1)
        self.safe=max(0,self.safe-1)
        if z[4][1]>20 and old[4][1]<=20:
            self.queued=0
            if old[3-i]==5 and g==9:
                self.delivered+=1
                self.pulse25=92
        if g==5 and q%9>=5:
            self.queued+=1
        if self.ready>=11:
            self.safe=49
            if self.ready==11:self.delays+=1
        if q==52 and self.reader.still>6:
            self.congested+=1
        if h==3 and old[2+i]==1 and face(old[i])in BITS:
            self.origin=12
        self.origin=max(0,self.origin-1)
    def assistant(self,k,z,i,t):
        q=z[1-i]//4;g=z[3-i];lower=z[4][1]
        right=q%9>=5
        if self.kind==0 or t<28 or self.ready>=16 or self.cut:return False
        recent=self.since_pick<73 or self.since_sale<94
        loaded=g in(5,9)and right and self.reader.still<=9
        stopped=self.reader.still>=9 and self.ready>0
        if self.kind==1:return True
        if self.kind==2:return loaded or recent
        if self.kind==3:return loaded or recent or self.sold>=2 and self.since_sale<122
        if self.kind==4:return not stopped and (self.since_pick<61 or g==5 and right or self.plate and right and g==1)
        if self.kind==5:return not self.safe and (loaded or self.pulse25 or not self.delivered and self.last<85)
        if self.kind==6:return not self.safe and (loaded or recent and (g!=3 or right))
        if self.kind==7:return not self.safe and (loaded or self.pulse25 and self.delivered>self.delays)
        if self.kind==8:return loaded or not self.safe and recent and right
        return not self.safe and (loaded or right and g==1 or recent)
    def batch(self,k,z,i,t,stock,block,assist):
        s,b,h,g,pots,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5]);q=b//4
        lower=pots[1]
        cap=self.limit;mask=self.mask
        if self.reserve:cap=0
        overlap=self.strategy not in(0,4,6,8)
        if self.strategy in(3,4,7) and self.junction>=7:
            mask=15;cap=min(1,cap)
        if assist:
            n=max(1,lower-20)if lower>20 else 3
        else:
            n=min(2 if self.strategy not in(2,8)else 4,max(1,t//66+1))if overlap else 1
        if self.strategy==6 or self.strategy==7:
            if not assist:return Base.choose_job(self,k,z,i,t,stock,block)
        if h==3 and lower<=20 and not assist:
            return Base.choose_job(self,k,z,i,t,stock,block)
        if h==1 and lower<=20 and q==52 and self.reader.still>=5 and not self.ready>=11:
            assist=True;n=3
        for busy in (block,-1)if block!=-1 else(-1,):
            options=[]
            if assist:
                starts=voyage.jobs(k,s,h,stock,n,cap,busy)
            else:
                starts=kiln.events(k,s,h,lower,stock,n,cap,mask,busy)
            for dt,y,cell,path in starts:
                if h==3 and cell in BITS and (cell in it or not mask&BITS[cell]):continue
                if assist:score=dt+supply_eta(k,*y,cap,mask)
                else:score=dt+kiln.eta(k,*y,cap,mask)
                if score>=800:continue
                if y[0]//4==q and cell not in SERVICE:score+=min(25,3+self.reader.still+self.reader.clash*3)
                if self.reader.clash and k.moves[s][path[0]]//4==q:score+=3
                if self.junction>=7 and y[0]//4 in(13,22,31,40)and q in(13,22,31,40):
                    score+=min(14,3+self.reader.still)
                if h==1 and cell==9 and self.stocking and stock:score+=7
                if h==3 and cell==32 and lower<=20:
                    score+=max(0,lower+4-dt)
                if cell==61 and self.stocking:score+=18
                if self.strategy>=5 and cell==61 and lower<11:score-=8
                if self.strategy==9 and g==3 and self.feed and cell in BITS and h==3:score+=3
                options.append((score,dt,cell,y[0]))
            if options:
                _,_,cell,end=min(options)
                return end,cell
    def choose_job(self,k,z,i,t,stock,block):
        s,b,h,g,pots,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        assist=self.assistant(k,z,i,t)
        if h==1 and 9 in it.values():
            best=closest(k,s,block,[x for x,v in it.items()if v==9])
            if best is not None:return best
        if pots[0]<=20 and h in(1,3):
            if h==1 and not assist:
                choice=closest(k,s,block,[61]+[x for x,v in it.items()if v==5])
                if choice:return choice
        if h==1 and min(pots)<=20 and 5 in it.values()and not assist:
            best=closest(k,s,block,[61]+[x for x,v in it.items()if v==5])
            if best is not None and best[1]!=61:return best
        if h in(1,3):
            best=self.batch(k,z,i,t,stock,block,assist)
            if best:return best
        if h==5 and min(pots)<=20:
            jobs=[]
            for cell,tm in zip(k.pots,pots):
                if tm>20:continue
                for end,path in journeys(k,s,-1).get(cell,()):
                    w=max(len(path),tm+1)+k.dist[17][end]
                    if b//4==end//4:w+=min(20,2+self.reader.still)
                    jobs.append((w,len(path),end,cell))
            if jobs:return min(jobs)[2:]
        return Base.choose_job(self,k,z,i,t,stock,block)

