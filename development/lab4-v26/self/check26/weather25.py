"""Forecast visible navigation choices. Only the current rollout contributes evidence."""
from functools import lru_cache
import math
from cross import routes
from dynamics import step,advance17
from work13 import enact

@lru_cache(49152)
def nominal(k,q,v,h,ts,it,style):
    """Match public distance and turning preferences without sampling private noise."""
    if style>=3:
        from grain25 import guess
        return guess(k,q,v,h,ts,it,style)
    options=[]
    reach=routes(k,q)
    def add(c,base):
        d=reach.get(c)
        if d is not None:
            distance,turn=divmod(d[0],10)
            options.append((base+distance+.1*turn,c,d[1]))
    left=q in k.feed
    need=max(ts)>20
    hot=min(ts)<=20
    if v==9:
        for c in k.goals:add(c,0)
    elif v==3 or v==5:
        for p,t in zip(k.pots,ts):
            if v==3 and t>20:add(p,0)
            if v==5 and t<=20:add(p,float(t)*(.1 if style==2 else .2))
        if not options or left:
            busy=dict(it)
            if left:
                for b in k.bridge:
                    if b not in busy:add(b,3)
            if not options and not (need if v==3 else hot):
                for c in k.counters:
                    if c not in busy:add(c,12)
    else:
        bowl=hot and h!=5
        for c,a in it:
            if a==9:add(c,-20 if style==1 else -12)
            if not left:
                if a==5 and bowl:add(c,-8 if style==1 else -4)
                if a==3 and need:add(c,0)
        if bowl and (not left or not any(a==5 for _,a in it)):
            for c in k.plates:add(c,-7 if style==1 else -3)
        if need and (not left or sum(a==3 for _,a in it)<2):
            for c in k.onions:add(c,1)
    return min(options)[2] if options else -1

def aim(k,z,j,style):
    return nominal(k,z[j],z[j+2],z[3-j],z[4],z[5],style)

def predict(k,z,j,style):
    a=aim(k,z,j,style)
    if a<0 or a<4 and k.moves[z[j]][a]//4==z[1-j]//4:return 4
    return a

def joint(k,z,i,a,b):
    return step(k,z,*((b,a) if i else (a,b)))

@lru_cache(49152)
def advance(k,q,v,h,ts,it,style):
    b=nominal(k,q,v,h,ts,it,style)
    if b<0:b=4
    if b!=5:return b,k.moves[q][b],v,advance17(ts),it,0
    u,r=step(k,(q,q,v,h,ts,it),5,4)
    return b,q,u[2],u[4],u[5],r

class Log:
    def __init__(self):
        self.prev=None
        self.last=4
        self.t=0
        self.cost=[0.,0.,0.]
        self.fail=[0,0,0]
        self.moves=self.events=self.still=self.dry=self.clash=0
        self.style=0
        self.short=0.
        self.active=False
        self.route=[]
        self.last_hand=self.peer_hand=0
        self.hold=0
        self.cool=0
        self.repeat={}
        self.count=0
    def see(self,k,z,i):
        old=self.prev
        self.prev=z
        if old is None:return
        self.t+=1
        j=1-i
        self.cool=max(0,self.cool-1)
        same=z[j]//4==old[j]//4
        self.moves+=int(not same)
        self.events+=int(z[j+2]!=old[j+2])
        self.still=self.still+1 if same else 0
        self.last_hand=self.last_hand+1 if old[2+i]==z[2+i] else 0
        self.peer_hand=self.peer_hand+1 if old[2+j]==z[2+j] else 0
        blocked=k.moves[old[i]][self.last]//4!=z[i]//4
        self.clash=self.clash+1 if blocked else 0
        busy=any(t>20 and p<t or t<=20 and p>20 for t,p in zip(old[4],z[4]))
        busy|=9 in old[2:4] and 9 not in z[2:4] and z[5]==old[5]
        self.dry=0 if busy else self.dry+1
        if busy or old[2:]!=z[2:]:self.repeat.clear()
        self.count=self.repeat[z]=1+self.repeat.get(z,0)
        match=[]
        for a in range(6):
            end,_=joint(k,old,i,self.last,a)
            match.append(end==z)
        random_weight=sum(match[:5])*.2
        best=1
        for m,noise in enumerate((.05,.035,.025)):
            a=aim(k,old,j,m)
            ind=0.
            if a<0:a,ind=4,.15
            elif a<4 and k.moves[old[j]][a]//4==old[i]//4:
                a,ind=4,.10 if m==2 else .25
            p=noise+(1-noise)*ind
            self.cost[m]-=math.log(max(.000001,p*random_weight+(1-p)*match[a]))
            miss=int(not match[a])
            self.fail[m]+=miss
            best=min(best,miss)
        self.short=.91*self.short+best
        self.style=min(range(3),key=self.cost.__getitem__)
        if self.route and self.route[-1][0]!=z:self.route.clear()
    def accept(self,k,z,i,n=7):
        loss=min(self.fail)
        if self.active:
            if (self.t>14 and loss>max(3,.135*self.t) or self.short>3.6 
                 or self.peer_hand>=39 and self.still>=17):
                self.active=False
                self.route.clear()
                self.cool=8
        elif self.t>=n and loss<=max(1,.086*self.t) and self.short<1.65 and not self.cool:
            self.active=True
        return self.active
    def commit(self,k,z,i,seq,take=37):
        self.route=[]
        for a in seq[:take]:
            self.route.append((z,a))
            z,_=joint(k,z,i,a,predict(k,z,1-i,self.style))
        self.route.reverse()
    def send(self,e,o,old,a):
        if a is None:
            self.route.clear()
            self.last=old(e,o)
        else:
            e.new25=getattr(e,'new25',0)+1
            self.last=enact(e,int(a))
        return self.last
