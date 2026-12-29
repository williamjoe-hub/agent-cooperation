"""A bounded, ordered search on event nodes with exact reachable peer masks."""
from motion29 import Motion, bits
from events25 import solve, progress, INV, POT, clock, incident
from events26 import market, rate, build, bias
from events28 import Plan as OldPlan, seeds
from functools import lru_cache
from time import perf_counter


from events29 import Shift as BaseShift


class Shift(BaseShift):
    def __init__(self,k,arms,lag,mode,gap=3):
        super().__init__(k,arms,lag,mode)
        self.gap=gap

    def edges(self,z):
        x,ms,a,b,v,w,s=z
        mask=ms>>self.n
        n=self.n
        A=self.jobs(a,b,v,w,s)
        B=self.jobs(b,a,v,w,-s)
        reach=self.addr(x,mask)
        l0=l1=200
        if A and B:
            for y,rest,_,_,stock in A:
                if stock and not s:continue
                d=reach[y][0]+1
                val=rest if rest>d else d
                if val<l0:l0=val
            for y,rest,_,_,stock in B:
                if stock and not s:continue
                d=reach[y+n][0]+1
                val=rest if rest>d else d
                if val<l1:l1=val
        gap=self.gap
        for flip,tasks,flag,peer,other in ((0,A,0,l1,b),(1,B,n,l0,a)):
            for y,rest,new,i,g in tasks:
                V=(23 if new==9 else v-1) if i==1 else -1
                W=(23 if new==9 else w-1) if i==2 else -1
                reward=int(i==3)
                if flip and not rest and ms>>y&1:
                    child=(y,1<<(n+x),new,other,v if V<0 else V,w if W<0 else W,g)
                    yield child,0,reward,1
                limit=peer+gap
                if g:
                    if s or other!=1:
                        limit=peer+1
                    else:
                        limit=peer+gap+2
                if rest>limit or reach[y+flag][0]>=limit:continue
                for d,out in self.after(x,mask,y+flag,rest):
                    if d>limit:break
                    m=incident(v,d) if V<0 else V
                    r=incident(w,d) if W<0 else W
                    yield (y,out,new,other,m,r,g),d,reward,flip


class Plan(OldPlan):
    def __init__(self,k,cap=86000,lag=2,sh=3,scale=1.12,mode=0,hold=3,gap=4):
        t0=perf_counter()
        self.k=k
        self.arms=market(k,sh)
        self.net=c=Shift(k,self.arms,lag,hold,gap)
        self.geometry=perf_counter()-t0
        self.beta=rate(k)*scale
        t1=perf_counter()
        roots=[(x,(-mask)<<c.n,a,b,v,w,h) for x,mask,a,b,v,w,h in seeds(c,mode)]
        self.states,self.index,self.edges,ptr=build(c,roots,cap,eta=self.beta)
        self.build=perf_counter()-t1
        t2=perf_counter()
        self.eta,self.policy=solve(self.states,self.edges,ptr)
        self.policy_time=perf_counter()-t2


