"""Adaptive wall-slot capacity and short-horizon delivery plans for weak helpers."""
from functools import lru_cache
from life import Guard as Basic
from brigade24 import face,events,BITS,SERVICE,finish
from tureen24 import extra_jobs

@lru_cache(42000)
def eta(k,s,h,up,down,stock,n,limit):
    if n<=0:return 0
    if limit>=4:return finish(k,s,h,up,down,stock,n)
    ans=999
    cap=stock.bit_count()
    for dt,z,c,path in events(k,s,h,up,down,stock):
        if h==3 and cap>=limit and c in BITS:continue
        ans=min(ans,dt+eta(k,*z,n-int(c==17),limit))
    return ans

class Guard(Basic):
    def __init__(self):
        super().__init__()
        self.passes=0;self.returns=0;self.recent_load=0
        self.lane=0;self.linger=0;self.stack=0
    def watch(self,k,z,i,last):
        before=self.reader.old
        super().watch(k,z,i,last)
        if before is None:return
        j=i^1;p=z[i]//4;q=z[j]//4
        drop=before[j+2]==3 and z[j+2]==1 and face(before[j]) in BITS
        if drop:self.passes+=1
        self.recent_load=max(0,self.recent_load-1)
        if before[j+2]==3 and z[j+2]==1 and face(before[j])in k.pots:
            self.recent_load=49
        if before[i+2]==1 and z[i+2]==3 and face(before[i])in BITS:
            self.returns=14
        self.returns=max(0,self.returns-1)
        self.lane=min(40,self.lane+2) if q in(13,22,31,40,49)else max(0,self.lane-1)
        self.linger=min(40,self.linger+2) if q%9<=2 else max(0,self.linger-1)
    def choose_job(self,k,z,i,t,stock,block):
        s,b,h,g,pots,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        p=s//4;q=b//4
        variant=self.strategy
        if not variant:return super().choose_job(k,z,i,t,stock,block)
        count=min(6,max(1,t//60+1))
        if variant in (1,2):cap=4 if variant==1 else 2
        elif variant in (3,4,5):
            cap=3 if variant==5 else 2
            count=min(count,2 if variant==3 else 1)
        elif variant in (6,7,8,9):
            if self.lane>=6 or self.recent_load or self.linger>13 and variant in(6,7):
                return super().choose_job(k,z,i,t,stock,block)
            cap=3 if variant in (7,8) else 2
            if variant in(8,9):count=min(count,2)
        elif variant in(10,11,12,13):
            if self.lane>=4 or self.recent_load or q%9<5 or self.passes>1:
                return super().choose_job(k,z,i,t,stock,block)
            count=min(count,(6,6,1,2)[variant-10])
            cap=2 if variant in(10,12)else 4
        else:
            if self.lane>=6 or self.recent_load or self.returns:
                return super().choose_job(k,z,i,t,stock,block)
            cap=2
            count=min(count,1 if variant==14 else 2)
        if self.returns or self.reserve:cap=0
        occ=dict(it)
        def rank(job):
            dt,child,c,path=job
            value=dt+eta(k,*child,count-int(c==17),cap)
            if c not in SERVICE and child[0]//4==q:
                value+=min(32,5+self.reader.still+3*self.reader.clash)
            if self.reader.clash and k.moves[s][path[0]]//4==q:value+=3
            if h==1:
                if self.stocking and min(pots)<=20 and c==61:value+=80
                if self.stocking and c==9 and stock:value+=10
                if c in BITS and q in(13,22,31,40) and self.lane>7:value+=8
            if h==3 and c==6 and pots[1]>20:
                if pots[0]>21:value+=9
                if self.far>7:value+=25
            return value,dt,c
        for obstacle in (block,-1) if block!=-1 else (-1,):
            jobs=[job for job in events(k,s,h,*pots,stock,obstacle)
                  if not(h==3 and (job[2]in occ or job[2]in BITS and stock.bit_count()>=cap))]
            jobs+=list(extra_jobs(k,s,h,*pots,stock,it))
            if not jobs:continue
            while True:
                best=min(jobs,key=rank)
                if count==1 or rank(best)[0]<=t:break
                count-=1
            return best[1][0],best[2]
        return super().choose_job(k,z,i,t,stock,block)
    def plan(self,k,z,i,t,mode):
        self.strategy=mode//1000
        return super().plan(k,z,i,t,mode%1000)

