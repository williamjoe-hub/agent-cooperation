"""Merge countdowns which cannot be observed by a plate before they expire."""
from events32 import Store,staging
from events28 import Plan as OldPlan,seeds
from events26 import build,market,rate
from events25 import solve
from functools import lru_cache
from time import perf_counter


class Thermal(Store):
    def __init__(self,k,arms,stash,lag,allow,gap):
        super().__init__(k,arms,stash,lag,allow,gap)
        c=[x for x,h,f,g in arms+stash if h==5]
        b=k.plates[0]
        self.arrive=tuple((k.dist[b][s],)+tuple(min([k.dist[p][s]]+[k.dist[x][s]+k.link[x,p]for x in c]) for p in k.pots)for s in self.poses)
        self.B=tuple(min([k.link[b,p]]+[k.link[b,x]+k.link[x,p]for x in c])for p in k.pots)
        self.free=sum(1<<q for q in self.at[1])
        self.potmask=tuple(sum(1<<q for q in self.at[3+j]) for j in (0,1))
        self.minima=lru_cache(16000)(self._minima)
        self.bounds=lru_cache(40000)(self._bounds)

    def _minima(self,mask):
        ans=[]
        while mask:
            b=mask&-mask;mask-=b
            ans.append(self.arrive[b.bit_length()-1])
        return tuple(map(min,zip(*ans)))

    def _bounds(self,x,ms,a,b,s):
        peer=self.minima(ms>>self.n)
        me=self.arrive[x]
        delay=0 if ms & self.free else min(peer[0],me[0])
        u,v=self.B[0]+delay,self.B[1]+delay
        if a%10==5:
            u=min(u,me[1]);v=min(v,me[2])
        if b%10==5:
            u=0 if ms&self.potmask[0] else min(u,peer[1],2)
            v=0 if ms&self.potmask[1] else min(v,peer[2],2)
        if abs(s)%10==5:
            h=(abs(s)%10000)//10-1
            source=self.arrive[h]
            u=min(u,source[1]);v=min(v,source[2])
        return u,v

    def normalize(self,z):
        x,m,a,b,v,w,s=z
        if min(v,w)>20:return z
        f,g=self.bounds(x,m,a,b,s)
        U=0 if v<=20 and v<=f else v
        V=0 if w<=20 and w<=g else w
        if (v,w)==(U,V):return z
        return x,m,a,b,U,V,s

    def translate(self,z):
        return self.normalize(super().translate(z))

    def edges(self,z):
        for child,d,r,f in super().edges(z):
            yield self.normalize(child),d,r,f


class Plan(OldPlan):
    def __init__(self,k,cap=90000,lag=2,sh=3,scale=1.12,mode=0,gap=4,allow=0,keep=1,items=(3,5),slack=4):
        t0=perf_counter()
        self.k=k
        self.arms=market(k,sh)
        self.stash=staging(k,self.arms,keep,items,slack)
        self.net=c=Thermal(k,self.arms,self.stash,lag,allow,gap)
        self.geometry=perf_counter()-t0
        self.beta=rate(k)*scale
        t1=perf_counter()
        roots=[c.normalize((x,(-mask)<<c.n,a,b,v,w,h)) for x,mask,a,b,v,w,h in seeds(c,mode)]
        self.states,self.index,self.edges,ptr=build(c,roots,cap,eta=self.beta)
        self.build=perf_counter()-t1
        t2=perf_counter()
        self.eta,self.policy=solve(self.states,self.edges,ptr)
        self.policy_time=perf_counter()-t2

