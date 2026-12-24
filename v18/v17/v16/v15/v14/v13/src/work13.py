"""Online evidence about jobs completed, independent of teammate identity."""
from functools import lru_cache
from dynamics import step
from cross import predict,serve
from robust import journeys
@lru_cache(128)
def area(k):
    if k.feed or k.bridge or len(k.pots)!=2:return -1
    if any(len(d)!=len(k.moves) for d in k.dist.values()):return -2
    if k.ring:return 1
    axes=tuple(zip(*(divmod(c,k.w) for c in k.floor)))
    doors=max(sum(axis.count(a)==1 for a in range(min(axis)+1,max(axis))) for axis in axes)
    return 0 if not doors else 2 if doors==1 else 3
class Record:
    def __init__(self):
        self.prior=None
        self.n=self.dry=self.hand=self.static=self.heat=self.since=self.reps=0
        self.jobs=[0]*3
        self.events=self.attempts=self.carry=0
        self.lastcells=[]
        self.timeouts=0
        self.history=[]
        self.lock=None
        self.stack=[]
        self.counts=[0]*3
    def see(self,k,z,i):
        j=1-i
        last=self.prior
        self.prior=z
        if last is None:return
        self.n+=1
        a,b=last[2+j],z[2+j]
        self.dry=0 if last[4]!=z[4] else self.dry+1
        self.hand=0 if a!=b else self.hand+1
        self.events+=int(a!=b)
        self.heat=self.heat+1 if min(z[4])==0 else 0
        self.static=self.static+1 if last[j]//4==z[j]//4 else 0
        self.carry=self.carry+1 if last[2+i]==z[2+i] else 0
        successful=(a==3 and b==1 and any(u>20 and v<u for u,v in zip(last[4],z[4])))
        other=(a==5 and b==9)
        deliver=(a==9 and b==1 and not any(h==9 for c,h in z[5]))
        self.jobs[0]+=int(successful)
        self.jobs[1]+=int(other)
        self.jobs[2]+=int(deliver)
        self.since=0 if successful or other or deliver else self.since+1
        if a!=b or z[2+i]!=last[2+i]:self.lastcells.clear()
        self.reps=self.lastcells.count((z[i]//4,z[j]//4))
        self.lastcells.append((z[i]//4,z[j]//4))
        if len(self.lastcells)>12:self.lastcells.pop(0)
        for m in range(3):
            act=predict(k,last,j,m)
            # The opponent's rotation is visible even if motion was blocked.
            face=z[i]%4 if z[i]!=last[i] else (5 if z[2+i]!=last[2+i] else 4)
            u,_=step(k,last,*((act,face)if i else(face,act)))
            self.counts[m]+=int((u[j],u[2+j])!=(z[j],b))
    def error(self):return min(self.counts)/max(self.n,1)
def enact(e,move):
    if move is None:return None
    a=e.response
    a.reset_motion()
    if hasattr(a,'chosen8'):a.chosen8.clear()
    if hasattr(a,'seq9'):a.seq9.clear()
    a.last=a.generic.last=move
    e.exchange.clear()
    e.touched=getattr(e,'touched',0)+1
    return move
@lru_cache(65536)
def track(k,s,b,g):
    return tuple((len(path),path,x)for x,path in journeys(k,s,b).get(g,()))
