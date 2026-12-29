"""Conditionally specialize after observing repeated attempts at a single-access source."""
from functools import lru_cache
from dynamics import encode,step
from cross import predict
from work13 import area,enact
import aisle25,rapid25,carriage25,supply25
MODE=0

class History:
    def __init__(self):
        self.a=4
        self.z=None
        self.r=supply25.History()
        self.errors=[0,0,0]
        self.n=self.conflicts=self.blocked=self.flat=0
        self.active=False
        self.served=0
        self.hot=0
        self.lane=0
        self.last=0
        self.cooldown=0
        self.ok=False
        self.equal=0
    def observe(self,k,z,i,inside,gate):
        old=self.z
        self.z=z
        if old is None:return
        j=1-i
        self.n+=1
        for m in range(3):
            b=predict(k,old,j,m)
            end,_=step(k,old,*((b,self.a)if i else(self.a,b)))
            self.errors[m]+=int(end!=z)
        score=9 in old[2:4] and 9 not in z[2:4] and old[5]==z[5]
        self.served+=int(score)
        self.cooldown=max(0,self.cooldown-1)
        if score:self.last=self.n
        self.hot=self.hot+1 if min(z[4])==0 else 0
        self.flat=self.flat+1 if old[4]==z[4] else 0
        x,y=z[i]//4,z[j]//4
        tight=x in inside or x==gate
        narrow=y in inside or y==gate
        self.lane+=int(tight and narrow)
        if k.moves[old[i]][self.a]//4!=x:
            self.conflicts+=1
            if tight and narrow:self.blocked+=1
        elif not narrow or not tight:self.blocked=max(0,self.blocked-1)
        self.equal=self.equal+1 if old[2:4]==z[2:4] else 0

def attempt(k,z,i,r,left):
    info=supply25.aisle(k)
    if info is None or info[-2]:return
    neighbors,steps,gate,inside,inner,depth,dist,alt,pots=info
    r.observe(k,z,i,inside,gate)
    r.r.a=r.a
    move=supply25.attempt(k,z,i,r.r,left)
    if move is None or r.n<12:return
    n=r.n
    misses=min(r.errors)
    if r.active and misses<.085*n:r.active=False
    if not r.active:
        cutoff=(.145,.13,.15,.11,.14,.155,.15,.13)[MODE]
        minimum=(4,4,3,3,4,4,5,4)[MODE]
        if misses<max(minimum,cutoff*n):return
        if MODE==1 and r.conflicts<3 and n-r.last<60:return
        if MODE==2 and r.r.taken==0:return
        if MODE==3 and r.blocked<2 and r.lane<4:return
        if MODE==4 and r.lane<2:return
        if MODE==5 and r.blocked<4 and r.conflicts<7:return
        if MODE==6 and n-r.last<53:return
        if MODE==7 and r.r.filled==0:return
        r.active=True
    if MODE in (1,5) and r.served*47>n+25 and r.r.taken<2:return
    if MODE in(2,4,7) and n-r.r.last_job>47:return
    return move

def choose(e,obs,old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e,'reserve25'):e.reserve25=History()
    r=e.reserve25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=aisle25.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

