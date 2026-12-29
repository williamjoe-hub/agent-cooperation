"""Current-episode teammate adaptation with separate models for the four inventories."""
from functools import lru_cache
from cross import predict
from dynamics import step
from robust import intent
from aisle24 import Log as Watch
# Service threshold, penalty for an unfinished pot, service-time preference,
# collision response, and wait behaviour when carrying surplus ingredients.
TRIPS=((21,1,.68,0,0),(2,5,.68,0,0),(9,5,.68,0,0),(14,1,.41,1,0),
       (3,6,.21,1,1),(21,0,.10,2,1),(-1,0,.48,2,2),(11,3,.65,1,2),
       (18,4,.55,2,0),(5,2,.28,0,1))
K=10+len(TRIPS)

@lru_cache(16384)
def station(k,s,h,v,t,it,mode):
    eta,weight,lift,avoid,extra=TRIPS[mode]
    d=k.dist
    if h==9:return k.goals[0]
    empty=max(t)>20
    active=min(t)<=20
    if h==3 and empty:
        p0,p1=k.pots
        if t[0]<=20:return p1
        if t[1]<=20:return p0
        return p0 if d[p0][s]+weight*(t[0]-t[1])<=d[p1][s]else p1
    if h==5 and active:
        p0,p1=k.pots
        if t[0]>20:return p1
        if t[1]>20:return p0
        return p0 if d[p0][s]+lift*(t[0]-t[1])<=d[p1][s]else p1
    if h!=1:
        if h==3 and v==5 and not extra:
            p=k.pots[int(t[1]<t[0])]
            return p if d[p][s]>2 else None
        if extra==2:return None
        stock=dict(it)
        return min((c for c in k.counters if c not in stock),key=lambda c:d[c][s],default=None)
    if it:
        soup=[c for c,w in it if w==9]
        if soup:return min(soup,key=lambda c:d[c][s])
    if active and (v!=5 or max(t)<=20) and (not empty or min(t)<=eta):
        ready=k.plates+tuple(c for c,w in it if w==5)
    elif empty or v==5:
        ready=k.onions+tuple(c for c,w in it if w==3)
    elif extra==2:return None
    else:ready=k.plates+tuple(c for c,w in it if w==5)
    if len(ready)==1:return ready[0]
    return min(ready,key=lambda c:d[c][s])

def direction(k,z,j,mode):
    if mode<3:return predict(k,z,j,mode)
    if mode<10:return intent(k,z,j,mode-3)
    attr=mode-10
    s,q,h,v,t,it=z[j],z[1-j],z[j+2],z[3-j],z[4],z[5]
    goal=station(k,s,h,v,t,it,attr)
    if goal is None:return 4
    a=k.first[goal][s]
    if a<4 and k.moves[s][a]//4==q//4:
        avoid=TRIPS[attr][3]
        if avoid==2:return a
        det=k.detour(s,q//4,goal)
        if det>=0:return det
        if not avoid and (v in (5,9) or h==1):
            return next((u for u,b in enumerate(k.moves[s][:4]) if b//4 not in(s//4,q//4)),4)
        return 4
    return a

def context(z,j):
    t=z[4];m=z[3-j]
    return z[j],z[j+2],t[0]<=20,t[1]<=20,m==5,min(t)<6

def movement(k,o,z,i,a):
    j=1-i
    if z[j+2]!=o[j+2]:return 5
    opt=z[j]%4
    if z[j]!=o[j] or k.moves[o[i]][a]//4!=z[i]//4:return opt
    return 4

def residual(k,z,j,b,memory):
    r=memory.get(context(z,j))
    if not r:return b
    n=sum(r)
    m=max(r)
    if n<2 or m<2 or m<.59*n:return b
    a=r.index(m)
    if a==5 and b!=5 and m<3:return b
    if a<4 and k.moves[z[j]][a]//4==z[1-j]//4 and m<5:return b
    return a

class Log(Watch):
    def __init__(self):
        super().__init__()
        self.costs={m:[0]*K for m in (1,3,5,9)}
        self.totals=[0]*K
        self.samples={m:0 for m in (1,3,5,9)}
        self.memory={}
        self.cache={}
        self.epoch=0
        self.go=False
        self.mode={m:0 for m in self.samples}
        self.plan=[]
        self.missing=0
        self.steps=0
        self.faults=0
        self.predicts=0
        self.memo={}
        self.searches=0
    def see(self,k,z,i):
        o=self.prev
        super().see(k,z,i)
        if o is None:return
        j=1-i
        h=o[j+2]
        l=self.costs[h]
        self.samples[h]+=1
        observed=movement(k,o,z,i,self.a)
        a=self.a
        actual=z[j],z[j+2]
        loss=[]
        for b in range(6):
            v,_=step(k,o,*((b,a) if i else(a,b)))
            loss.append(int((v[j],v[j+2])!=actual))
        self.predicts+=1
        self.faults+=loss[self.forecast(k,o,j)] if self.n>1 else 0
        for m in range(K):
            wrong=loss[direction(k,o,j,m)]
            l[m]+=wrong
            self.totals[m]+=wrong
        row=self.memory.setdefault(context(o,j),[0]*6)
        row[observed]+=1
        if self.n<16 or self.n%8==0:
            chosen={u:min(range(K),key=lambda m:self.costs[u][m]+.15*self.totals[m]) for u in self.samples}
            if chosen!=self.mode or self.n%32==0:
                self.mode=chosen
                self.memo.clear()
                self.cache.clear()
    def forecast(self,k,z,j):
        b=direction(k,z,j,self.mode[z[2+j]])
        return residual(k,z,j,b,self.memory)
    def error(self):
        return min(self.err)/max(1,min(self.n,52))
    def risk(self):
        return sum(min(x)for x in self.costs.values())/max(1,self.n)

