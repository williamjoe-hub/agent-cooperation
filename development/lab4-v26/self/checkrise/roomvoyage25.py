"""Center-stove production planning with replenishment during a likely partner pickup."""
from functools import lru_cache
from collections import Counter
from brigade24 import WALL,BITS,face,SERVICE
from tureen24 import Guard as Driver,clear_hand
from robust import journeys

@lru_cache(1024)
def moves(k,s,h,block=-1):
    if h==1:targets=(9,)+WALL
    elif h==3:targets=(32,)+(WALL if s//4%9<=2 else ())
    else:targets=()
    paths=journeys(k,s,block)
    return tuple((cell,pose,path) for cell in targets for pose,path in paths.get(cell,())
                 if cell not in BITS or pose//4==cell+(1 if h==1 else -1))

def jobs(k,s,h,stock,n,cap,block=-1):
    for cell,pose,path in moves(k,s,h,block):
        w=stock;x=n
        if cell==32:
            x-=1
        elif cell!=9:
            bit=BITS[cell]
            if h==1:
                if not stock&bit:continue
            elif stock&bit or stock.bit_count()>=min(cap,n-1):continue
            w^=bit
        yield len(path),(pose,4-h,w,x),cell,path
@lru_cache(24000)
def eta(k,s,h,stock,n,cap):
    if n<=0:return 0
    best=888
    for dt,y,c,path in jobs(k,s,h,stock,n,cap):
        best=min(best,dt+eta(k,*y,cap))
    return best
def closest(k,s,block,targets):
    def choice(q):
        return min(((len(path),pose,cell)for cell in targets for pose,path in journeys(k,s,q).get(cell,())),default=None)
    record=choice(block) or choice(-1)
    if record is not None:return record[1:]

class Planner(Driver):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.kind=mode%10;self.limit=mode//10%5
        self.variant=mode//50%4
        self.feed=self.pick=self.sold=self.plate=self.toss=self.upper=0
        self.served=0;self.quiet=0;self.dry=0
        self.ready=0;self.last=0;self.since_pick=900;self.since_sale=900
        self.blocked=0;self.floor=Counter();self.other=Counter()
        self.goal=None;self.expire=0;self.left=0;self.wait=0;self.cold=0;self.cut=0
        self.runs=0;self.status=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if old is None:return
        j=i^1;s,b,h,g=z[i],z[j],z[2+i],z[2+j]
        self.since_pick+=1;self.since_sale+=1;self.last+=1
        self.quiet+=1;self.dry+=1
        if z[4][1]==0:self.ready+=1
        else:self.ready=0
        self.cut=max(0,self.cut-1)
        if z[4]!=old[4] and any(a>20 or b>20 for a,b in zip(z[4],old[4])if a!=b):
            self.quiet=0
        for idx in (0,1):
            if old[idx+2]==9 and z[idx+2]==1 and face(old[idx])==17:
                self.served+=1;self.dry=0;self.quiet=0
        if old[j+2]!=g:
            c=face(old[j])
            self.other[old[j+2],c,g]+=1
            if old[j+2]==3 and c in k.pots:
                self.feed+=1;self.upper+=int(c==6)
            if g==5:self.plate+=1
            if g==9:
                self.pick+=1;self.since_pick=0
            if old[j+2]==9 and c==17:
                self.sold+=1;self.since_sale=0
            if old[j+2]==3 and c in BITS:self.toss+=1
        self.floor[b//4]+=1
        self.left=self.left+1 if b//4%9<=2 else 0
        if self.reader.hand>=20:self.runs+=1
        if self.ready>17:self.cut=50
        if not self.reader.hand:self.wait=0
    def assistant(self,k,z,i,t):
        q=z[i^1]//4;g=z[3-i];pots=z[4]
        if self.kind==0 or t<27:return False
        if self.ready>=17 or self.cut:return False
        right=q%9>=5
        active=g in (5,9) and right and self.reader.still<=9
        fast=self.since_sale<94 or self.since_pick<74
        first=self.plate>0 and self.last<=145
        steady=fast or self.sold>=2 and self.since_sale<122
        if self.kind==1:return True
        if self.kind==2:return active or right or fast
        if self.kind==3:return active or steady
        if self.kind==4:return False
        if self.kind==5:return active or steady or first
        if self.kind==6:return not self.served or active or fast
        if self.kind==7:return fast or right and g in (5,1) and self.plate>0
        if self.kind==8:return fast or right and g in (5,1,9) and self.reader.still<=6
        return self.last<=120 or fast or active or self.plate>0 and right
    def center(self,k,z,i,t,stock,n,cap,block):
        s,b,h,g,pots,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        opts=[]
        if self.reserve:cap=0
        for busy in (block,-1) if block!=-1 else(-1,):
            for cost,state,cell,path in jobs(k,s,h,stock,n,cap,busy):
                if h==3 and cell in it:continue
                end=state[0]//4
                if h==3 and cell==32 and pots[1]<=20:
                    if not stock and p%9<=2 and cap and pots[1]>9:cost+=6
                    if n==1:continue
                score=cost+eta(k,*state,cap)
                if q==end and cell!=9:score+=min(25,3+self.reader.still+3*self.reader.clash)
                if self.reader.clash and k.moves[s][path[0]]//4==q:score+=3
                if q in (13,22,31,40) and end in (13,22,31,40)and self.junction>=8:
                    score+=min(14,3+self.reader.still)
                if state[2] and cell in BITS and h==3 and self.variant==1:score+=2
                opts.append((score,cost,cell,state[0]))
            if opts:break
        if not opts:return
        score,cost,cell,end=min(opts)
        return end,cell
    def choose_job(self,k,z,i,t,stock,block):
        s,b,h,g,pots,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5]);p=s//4;q=b//4
        assist=self.assistant(k,z,i,t)
        if h==1 and 9 in it.values():
            best=closest(k,s,block,[x for x,v in it.items()if v==9])
            if best is not None:return best
        if h==1 and min(pots)<=20 and not self.stocking:
            if not assist or pots[0]<=20:
                best=closest(k,s,block,[61]+[x for x,v in it.items()if v==5])
                if best is not None:return best
        if h in(1,3)and (pots[1]>20 or assist and pots[0]>20):
            n=pots[1]-20 if pots[1]>20 else 3
            if self.variant==2 and assist:n+=3
            cap=self.limit
            if self.variant==3 and self.junction>=5:cap=0
            best=self.center(k,z,i,t,stock,n,cap,block)
            if best is not None:return best
        if h==3 and pots[0]>20 and pots[1]<=20:
            best=closest(k,s,block,[6])
            if best is not None:return best
        return super().choose_job(k,z,i,t,stock,block)
    def execute(self,k,z,i,end,cell):
        self.goal=cell
        if cell==32 and z[i+2]==3 and z[4][1]<=20 and z[i]//4==end//4:
            self.wait+=1
            if self.wait<=7 and self.ready<10:
                return end%4 if z[i]!=end else 4
            self.plans=None;self.cut=max(30,self.cut)
            alt=closest(k,z[i],-1,[6])
            if alt and z[4][0]>20:return super().execute(k,z,i,*alt)
        return super().execute(k,z,i,end,cell)
    def act(self,k,z,i,t):
        status=self.assistant(k,z,i,t)
        if status!=self.status and z[i+2]==1:self.plans=None
        self.status=status
        return super().plan(k,z,i,t)

