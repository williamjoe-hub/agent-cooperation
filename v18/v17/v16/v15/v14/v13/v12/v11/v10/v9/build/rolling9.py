"""Independent action search conditioned on the partner's observed decisions."""
from functools import lru_cache
from dynamics import step
from service8 import anticipate
from cross import predict
import heapq

def forecast(k,z,i,m):
    if m<3:return predict(k,z,i,m)
    if m==9:return 4
    return anticipate(k,z,i,m-3)

class Map:
    def __init__(self,k):
        self.f={}
        self.a={}
        self.ons={};self.bowls={};self.serves={}
        self.q={}
        self.sites={c:o for o,L in k.sites.items() for c in L}
        self.d=k.dist
        self.p=k.pots
        self.good={c for c in k.counters if any(k.link[o,c]+k.link[c,p]<=k.link[o,p]+2 for o in k.onions for p in k.pots)}
        for s,moves in k.moves.items():
            self.f[s]=s//4+(-k.w,k.w,1,-1)[s%4]
            self.a[s]=tuple(a for a,v in enumerate(moves[:4]) if v//4!=s//4)
            self.ons[s]=min(self.d[o][s] for o in k.onions)
            self.bowls[s]=min(self.d[o][s] for o in k.plates)
            self.serves[s]=min(self.d[o][s] for o in k.goals)
        self.turn={s:tuple((a,self.f[v]) for a,v in enumerate(moves[:4]) if v!=s and v//4==s//4) for s,moves in k.moves.items()}
    def valid(self,c,h,ts,stash,face):
        obj=self.sites.get(c)
        if obj in (4,6):return h==1 and (obj==4 or min(ts)<=21)
        if obj==8:
            t=ts[self.p.index(c)]
            return h==3 and t>20 or h==5 and (t==0 or not face and t==1)
        if obj==7:return h==9
        if obj==2:
            if h==1:return bool(stash) and c in dict(stash)
            return h!=9 and len(stash)<2 and (not stash or c not in dict(stash)) and (h==5 and min(ts)>20 or h==3 and (not max(ts)>20 or c in self.good))
        return False
    def acts(self,s,h,ts,stash):
        acts=list(self.a[s])
        for a,c in self.turn[s]:
            if self.valid(c,h,ts,stash,False):acts.append(a)
        if self.valid(self.f[s],h,ts,stash,True):acts.insert(0,5)
        acts.append(4)
        return acts
    @lru_cache(110000)
    def gain(self,s,h,t0,t1,needPlate):
        if h==9:return .977-.017*self.serves[s]
        if h==3:
            m=min(self.d[self.p[0]][s] if t0>20 else 16,self.d[self.p[1]][s] if t1>20 else 16)
            return .168-.014*m
        if h==5:
            m=min(max(self.d[self.p[0]][s],t0+1) if t0<=20 else 25,max(self.d[self.p[1]][s],t1+1) if t1<=20 else 25)
            return .132-.012*min(m,20)
        return -.011*(min(self.ons[s],self.bowls[s]) if needPlate else self.ons[s])
    def score(self,z):
        s,q,h,g,(t,u),stock=z
        no=(h==5)+(g==5)
        busy=(t<=20)+(u<=20)
        want=busy>no
        return (G[t]+G[u]+self.gain(s,h,t,u,want)+self.gain(q,g,t,u,want)
            +.045*len(stock)-.105*max(0,no-busy)-.055*max(0,(h==3)+(g==3)-max(1,max(0,t-20)+max(0,u-20))))
G=[.59+.009*(20-t) for t in range(21)]+[.378,.189,0]
@lru_cache(6)
def geom(k):return Map(k)
@lru_cache(8192)
def beam(k,z,i,mode,depth,width,end):
    pack=geom(k);j=1-i
    wave=[(0.,z,0,0,None)]
    seen={z:0}
    candidates=[]
    best=None
    for t in range(depth):
        candidates=[]
        local=set()
        for _,u,n,area,prev in wave:
            b=forecast(k,u,j,mode)
            for a in pack.acts(u[i],u[i+2],u[4],u[5]):
                v,d=step(k,u,*((b,a) if i else (a,b)))
                new=n+d
                if seen.get(v,-1)>=new:continue
                seen[v]=new
                bonus=area+new
                val=pack.score(v)
                value=new+val+.001*bonus
                candidates.append((value,v,new,bonus,(u,a,prev)))
        if not candidates:break
        wave=heapq.nlargest(width,candidates,key=lambda r:r[0])
        if end:
            pick=max(wave,key=lambda r:(r[2],r[3],r[0]))
            if best is None or pick[2]>best[2] or pick[2]==best[2] and pick[3]>=best[3]:best=pick
        else:best=wave[0]
    path=[]
    if best:
        p=best[-1]
        while p:
            u,a,p=p
            path.append((u,a))
    path.reverse()
    return tuple(path[:14])
@lru_cache(128)
def eligible(k):
    return len(k.pots)==2 and not k.bridge and not k.feed and all(len(k.dist[c])==len(k.moves) for c in k.first)

def act(actor,z,remaining,kind):
    k=actor.k;i=actor.i;j=1-i
    if not eligible(k) or actor.acc<10:return None
    if not hasattr(actor,'belief'):
        actor.belief=[0.]*7
        actor.old9=None;actor.steps9=0.;actor.path9=[]
        actor.idle9=0;actor.visits9=0
    old=actor.old9
    if old is not None:
        for m in range(7):
            b=forecast(k,old,j,m+3)
            v,r=step(k,old,*((b,actor.last) if i else (actor.last,b)))
            actor.belief[m]=.982*actor.belief[m]+int(z[j]!=v[j] or z[j+2]!=v[j+2])
        actor.steps9=.982*actor.steps9+1
        actor.idle9=actor.idle9+1 if z[2:4]==old[2:4] else 0
    actor.old9=z
    g=min(range(3),key=actor.scores.__getitem__)
    d=actor.scores[g]/actor.acc
    h=min(range(7),key=actor.belief.__getitem__)
    model=h+3
    err=actor.belief[h]/max(1,actor.steps9)
    if actor.steps9<7:return None
    if d<.14 or d<err-.02 and d<.22:
        if kind not in (2,8,9,10,11,12):return None
        model=g
    elif kind==2:return None
    if kind in (8,9,10):
        if remaining>(39,62,75)[kind-8]:return None
        if model>=3 and model!=9 and kind!=10:return None
        if model==9:return None
    if kind==11 and (actor.idle9<9 and not actor.path9 or min(z[4])>20):return None
    if kind==12 and (actor.idle9<14 and not actor.path9):return None
    if kind==13 and err>.28:return None
    if kind==3 and err>.24:return None
    if kind==4 and err<.22:return None
    if actor.idle9>28:
        actor.path9=[]
        return None
    if kind==5:model=5
    if actor.path9:
        u,a=actor.path9[-1]
        if z!=u and (kind==6 or u[i]!=z[i] or u[2:]!=z[2:] or k.moves[z[i]][a]//4==z[j]//4):
            actor.path9=[]
    if not actor.path9:
        depth,width=(63,23) if kind in (8,9,10,13) else ((50,10) if kind!=7 else (65,20))
        actor.path9=list(reversed(beam(k,z,i,model,min(depth,remaining),width,remaining<=depth)))
    if actor.path9:
        actor.visits9+=1
        return actor.path9.pop()[1]
    return None
