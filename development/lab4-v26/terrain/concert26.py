"""Intent and service rate from the other cook's current episode.

The model is deliberately small. Observed fills, plate pickups and occupancy
identify a service distribution. Predictions stop being trusted if a cook
starts waiting or repeatedly changes direction.
"""
from functools import lru_cache
from weather25 import Log
from dynamics import advance17, step

@lru_cache(8192)
def closest(k,q,it):
    busy=dict(it)
    return min((c for c in k.counters if c not in busy), key=lambda c:k.dist[c][q],default=None)

@lru_cache(32768)
def task(k,q,v,h,ts,it,style):
    """Route to one next interaction. style: loading bias, dish lead,
    use loose stock, assume the partner is blocked, progress fraction."""
    fill,lead,shelf,frozen,pace=style
    if frozen:return None
    d=k.dist
    if v==9:return k.goals[0]
    a,b=k.pots
    x,y=ts
    if v==3:
        if x>20 or y>20:
            if y<=20:return a
            if x<=20:return b
            return a if d[a][q]+fill*(x-y)<=d[b][q] else b
        return closest(k,q,it)
    if v==5:
        if x<=20 or y<=20:
            if y>20:return a
            if x>20:return b
            return a if max(d[a][q],x+1)+.11*d[a][q]<=max(d[b][q],y+1)+.11*d[b][q] else b
        return closest(k,q,it)
    o=k.onions[0]
    p=k.plates[0]
    if shelf and it:
        for c,w in it:
            if w==9:return c
            if w==3 and d[c][q]<d[o][q]:o=c
            if w==5 and d[c][q]<d[p][q]:p=c
    if min(ts)>20:return o
    if h==5 and max(ts)>20:return o
    if max(ts)<=20:return p
    if lead==-2:
        return o
    if lead==-1:
        return p if d[p][q]<=d[o][q]+6 else o
    if lead==42:
        burner=a if x<y else b
        return p if min(ts)<=d[p][q]+k.link[p,burner]+1 else o
    return p if min(ts)<=lead else o

@lru_cache(32768)
def motion(k,q,v,h,ts,it,style):
    c=task(k,q,v,h,ts,it,style)
    if c is None:return 4,q,v,advance17(ts),it,0
    a=k.first[c][q]
    if a!=5:return a,k.moves[q][a],v,advance17(ts),it,0
    z,r=step(k,(q,q,v,h,ts,it),5,4)
    return 5,q,z[2],z[4],z[5],r

class Member(Log):
    def __init__(self):
        super().__init__()
        self.fill=self.served=self.plate=self.take=0
        self.choice=self.lead=self.oppose=self.offer=0
        self.excess=self.ideal=0
        self.prefs=[0]*4
        self.start=None
        self.queue=[]
        self.marker=None
        self.target=None
        self.failures=0
        self.retreat=0
        self.used=0
        self.predicting=False
        self.loss=0
        self.wait=0
        self.conflicts=0
    def learn(self,k,z,i):
        old=self.prev
        self.see(k,z,i)
        j=1-i
        q=z[j]
        if old is None:
            self.start=(q,self.t)
            return
        v0,v=old[j+2],z[j+2]
        if v0==v:return
        c=q//4+(-k.w,k.w,1,-1)[q%4]
        if c not in k.dist:return
        p0,t0=self.start
        self.start=q,self.t
        dt=self.t-t0
        best=k.dist[c][p0]
        if v0!=5 and dt>=best:
            self.ideal+=best
            self.excess+=min(33,dt-best)
        if c in k.counters:
            self.offer+=int(v0==1)
        elif v0==9:
            self.served+=1
        elif v0==3:
            self.fill+=1
            x,y=old[4]
            if x>20 and y>20:
                a,b=k.pots
                for m,f in enumerate((0,2,5,12)):
                    cost=k.dist[a][p0]-k.dist[b][p0]+f*(x-y)
                    self.prefs[m]+=int((cost>0 and c==a)or(cost<0 and c==b))
        elif v0==5:
            self.take+=int(v==9)
        elif v0==1:
            self.plate+=int(v==5)
            if old[i+2]!=5 and min(old[4])<=20 and max(old[4])>20:
                self.choice+=1
                if v==5:
                    self.lead+=min(old[4])
                elif min(old[4])<=5:self.oppose+=1
    def beliefs(self,k,z,i,diverse):
        fill=(0,2,5,12)[min(range(4),key=lambda n:self.prefs[n]+(.7,.5,0,.4)[n])]
        lead=42
        if self.oppose>=max(2,self.plate+1):
            lead=-2
        elif self.plate>=2:
            if self.lead/self.plate<=3:lead=5
            elif self.lead/self.plate>=10:lead=20
            else:lead=10
        pace=(12+self.ideal)/(14+self.ideal+self.excess)
        pct=min(10,max(3,round(10*pace)))
        if self.peer_hand>14 and self.still>5 or self.peer_hand>=24:pct=max(2,pct-4)
        frozen=self.peer_hand>28 and self.still>8 or self.peer_hand>=49
        shelf=self.offer>=1
        main=fill,lead,shelf,frozen,pct
        if not diverse:return ((main,1.),)
        if frozen:return ((main,.75),((fill,lead,shelf,False,4),.25))
        slow=0 if fill>=2 else 5
        low=-2 if lead in (5,-2)or self.oppose else 6
        high=-1 if lead!=20 else 42
        weak=self.still>7 or self.peer_hand>23
        return ((main,.51),((slow,low,shelf,weak,max(3,pct-2)),.27),((fill,high,shelf,False,min(10,pct+1)),.22))
    def available(self):
        n=self.t
        miss=min(self.fail)
        if self.predicting:
            if n>=25 and miss<=.085*n:self.predicting=False
        elif n>=13 and miss>=max(4,.139*n) and (n>=30 or self.short>=1.38):
            self.predicting=True
        return self.predicting

