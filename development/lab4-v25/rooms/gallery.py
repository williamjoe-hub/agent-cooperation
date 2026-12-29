"""Control production with two transfer counters and a repeated center-pot service."""
from dynamo import Planner as Previous
from brigade24 import BITS,face,SERVICE
from robust import journeys
from cascade import supply_eta
from voyage import jobs,closest
from tureen24 import Guard as Solo
class Planner(Previous):
    def __init__(self,mode):
        start=mode//10%10 or 3
        super().__init__(50+start)
        self.recipe=mode%10;self.catch=mode//100%10
        self.timing=mode//1000%10;self.collect=mode//10000%10
        self.use=mode//100000%10
        self.slow=[0,0];self.speed=[0,0];self.last_seen=[0,0];self.touched=0
        self.cell25=None;self.volunteer=0;self.since_feed=900;self.activity=0
        self.lower=0;self.dropped=0;self.eaten=0;self.plates=0;self.first=0
        self.visible=0;self.first_pick=999;self.time=0;self.taken=0;self.pinned=0
        self.lock=0;self.cancel=0;self.block=0;self.unused=0;self.own_loads=0
        self.done25=0;self.lag=0;self.rightside=0;self.closed25=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if old is None:return
        self.time+=1
        p=z[i]//4;q=z[1-i]//4;g=z[3-i];h=z[2+i]
        self.lag=max(0,self.lag-1);self.closed25=max(0,self.closed25-1)
        self.since_feed+=1
        self.taken=self.taken+1 if g==old[3-i]else 0
        self.rightside=self.rightside+1 if q%9>=5 else 0
        self.pinned=self.pinned+1 if q==52 and q==old[1-i]//4 else 0
        if old[3-i]!=g:
            if g==5:self.plates+=1
            if g==9:
                self.first_pick=min(self.first_pick,self.time)
                if old[3-i]==5 and face(old[1-i])==32:
                    self.speed[self.touched]+=int(self.lag==0)
                    self.own_loads=0
            if g==3:
                if face(old[1-i])in BITS:self.eaten+=1
            if old[3-i]==3:
                if face(old[1-i])in k.pots:self.since_feed=0
                elif face(old[1-i])in k.counters:self.dropped+=1
        if old[2+i]!=h:
            target=face(old[i])
            if h==1 and old[i+2]==3:
                if target in(12,21):
                    self.touched=int(target==21);self.cell25=target
                    self.last_seen[self.touched]=self.time
                if target==32:self.own_loads+=1
        if self.ready==6:
            self.slow[self.touched]+=1;self.lag=25
        if self.pinned>=6 and g==5 and z[4][1]<=8 and dict(z[5]).get(12)==3:
            self.block+=1
        if self.ready>=10:self.closed25=54
    def assistant(self,k,z,i,t):
        base=super().assistant(k,z,i,t)
        if self.timing==0 or t<25:return base
        q=z[1-i]//4;g=z[3-i]
        if self.ready>=16:return False
        hungry=(self.plate and self.pick or self.plate>=2)
        active=g==5 and q%9>=5 and self.reader.still<8 or self.since_sale<55
        if self.timing==1:return base or active
        if self.timing==2:return base or not self.closed25 and q%9>=5 and self.plate>0 and g!=3
        if self.timing==3:return base and not(self.pinned>9 and self.ready>=5)or active
        if self.timing==4:return base or active or self.time<69 and self.feed>0
        if self.timing==5:return base or self.time<78 and self.feed>0 and q%9>=4
        if self.timing==6:return base or self.time<96 and self.plate>0
        if self.timing==7:return base or self.time<88 and not self.closed25 and g==1
        if self.timing==8:return (base or active)and not(self.ready>=7 and g!=5)
        return base or active or self.since_sale<108 and not self.closed25
    def layout(self,k,z,i,t):
        r=self.recipe
        central=self.shelf>0
        reverse=False
        if r==1:reverse=True
        if r==2:central=True;reverse=True
        if r==3:central=True
        if r==4:central=self.block or self.slow[0]
        if r==5:central=self.block or self.slow[0] or not self.speed[0]and self.eaten>0
        if r==6:central=self.block or self.slow[0] or self.dropped>=2
        if r==7:central=self.slow[0]>self.slow[1] or self.block
        if r==8:central=self.shelf or self.feed>=2
        if r==9:central=self.shelf or self.dropped>=1
        return 6 if central else 5, reverse
    def batch(self,k,z,i,t,stock,block,assist):
        if not assist:return super().batch(k,z,i,t,stock,block,False)
        s,b,h,g,pots,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        q=b//4;p=s//4;it=dict(items);lower=pots[1]
        mask,rev=self.layout(k,z,i,t);cap=2
        if self.reserve:cap=0
        n=max(1,lower-20)if lower>20 else 3
        soon=g==3 and self.taken<19 and (q%9>=4 or self.since_feed<36)
        if self.catch:
            enough=soon
            if self.catch==1:enough=soon and q%9>=4
            if self.catch==2:enough=soon and self.since_feed<56
            if self.catch==3:enough=soon and self.dropped<self.feed
            if self.catch==4:enough=soon and lower>20
            if self.catch==5:enough=g==3 and self.taken<14 and self.feed
            if self.catch==6:enough=g==3 and self.since_feed<59
            if self.catch==7:enough=g==3
            if self.catch==8:enough=soon and self.dropped<2
            if self.catch==9:enough=self.since_feed<32 and g==3
            if enough:n=max(1,n-1)
        for busy in(block,-1)if block!=-1 else(-1,):
            options=[]
            for dt,y,cell,path in jobs(k,s,h,stock,n,cap,busy):
                if h==3 and cell in BITS and (cell in it or not mask&BITS[cell]):continue
                score=dt+supply_eta(k,*y,cap,mask)
                if score>=800:continue
                if y[0]//4==q and cell not in SERVICE:score+=min(25,3+self.reader.still+self.reader.clash*3)
                if self.reader.clash and k.moves[s][path[0]]//4==q:score+=3
                if self.junction>=7 and y[0]//4 in(13,22,31,40)and q in(13,22,31,40):
                    score+=min(14,3+self.reader.still)
                if h==1 and cell==9 and self.stocking and stock:score+=7
                if h==3 and cell==32 and lower<=20:score+=max(0,lower+4-dt)
                if rev and h==3 and cell==30 and n>=3 and not stock:score-=1
                options.append((score,dt,cell,y[0]))
            if h==1 and items and self.collect:
                for x,value in items:
                    if value!=3 or x in BITS:continue
                    if self.collect==1 and p%9<4:continue
                    if self.collect==2 and x%9<5:continue
                    if self.collect==3 and n>1:continue
                    if self.collect==4 and q==52:continue
                    if self.collect==5 and lower<=20:continue
                    for end,path in journeys(k,s,busy).get(x,()):
                        dt=len(path)
                        penalty=0 if self.collect<=5 else (self.collect-6)*2
                        if q==end//4:penalty+=12
                        score=dt+supply_eta(k,end,3,stock,n,cap,mask)+penalty
                        options.append((score,dt,x,end))
            if options:
                _,_,cell,end=min(options)
                return end,cell

