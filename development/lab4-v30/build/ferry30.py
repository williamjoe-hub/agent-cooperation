"""Replan ingredient batches across interior walls using actual directed walk lengths."""
import itertools
from functools import lru_cache
from dynamics import encode
from option25 import paths,FAR
from track25 import Track
from rescue27 import send

@lru_cache(64)
def catalogue(k):
    if k.bridge or not k.plates or not k.goals or len(k.pots)!=2 or not k.onions:return ()
    def loop(p,c):
        return min((r.d+paths(k,r.end).get(p,FAR).d
          for s,d in k.dist[p].items() if d==1 and (r:=paths(k,s).get(c,FAR)).d<90),default=190)
    def supply(c):
        return min(loop(c,o) for o in k.onions)
    banks=[]
    trays={c:supply(c) for c in k.counters if sum(d==1 for d in k.dist[c].values())>=2}
    for i,p in enumerate(k.pots):
        direct=supply(p)
        pairs=sorted((loop(p,c)+d,c)for c,d in trays.items())
        keep=tuple(c for d,c in pairs[:4] if d+1<direct)
        if keep and direct<90:banks.append((i,p,keep))
    return tuple(banks)

@lru_cache(8192)
def programs(k,s,i,p,shelves):
    # Collect a load near the ingredient source, carry one the long way, then
    # take the remaining ingredients from the far faces of the same counters.
    def visit(trip):
        steps=[];total=0;q=s
        for target in trip:
            route=paths(k,q)
            if target<0:
                target=min(k.onions,key=lambda j:(route.get(j,FAR).d,j))
            path=route.get(target,FAR)
            if path.d>=90:return 990,()
            steps.append(target)
            total+=path.d;q=path.end
        return total,tuple(steps)
    options=[]
    for size in range(1,min(2,len(shelves))+1):
        direct,_=visit((p,)+(-1,p)*size)
        for subset in itertools.combinations(shelves,size):
            best=(999,())
            for a in itertools.permutations(subset):
                before=tuple(x for c in a for x in (c,-1))+(p,)
                for b in itertools.permutations(subset):
                    best=min(best,visit(before+tuple(x for d in b for x in (d,p))))
            cost,path=best
            if cost<direct:options.append((direct-cost,cost,path,subset))
    return tuple(options)

class Ferry:
    def __init__(self,k):
        self.w=Track()
        self.queue=[]
        self.last=None;self.delay=0;self.enter=-1
        self.pot=-1;self.count=0
        self.grab=0;self.left=0
    def move(self,e,o,old,config):
        threshold,style=config
        k=e.k;i=e.role
        z=encode(k,o);t=int(o['step']);w=self.w
        s,q,h,g=z[i],z[1-i],z[i+2],z[3-i]
        w.observe(k,z,i,t)
        last=self.last
        self.last=z
        if last:
            if last[3-i]==5 and g==9:self.grab+=1
            if last[3-i]==3 and g==1:self.left+=1
        a=w.last=int(old(e,o))
        if e.active or t<13 or t>383 or w.strong(9):
            self.queue.clear()
            return a
        if self.queue and last and h!=last[2+i]:self.queue.pop(0)
        items=dict(z[5])
        if self.queue and (w.blocked>=3 or t>self.delay or z[4][self.pot]<=20):
            self.queue.clear()
        if not self.queue and h==3 and t<=335 and t-self.enter>=19 and w.other(10):
            fresh=last is None or last[2+i]!=3
            if not fresh and self.enter>=0:return a
            if style==1 and (self.grab==0 or self.left>=3*self.grab+1):return a
            if style==2 and (g==3 or self.left>=max(3,2*self.grab)):return a
            if min(z[4])<=7 and g not in (5,9) and self.grab<2:return a
            best=None
            for j,p,sites in catalogue(k):
                need=z[4][j]-20
                if need<2:continue
                if g==3 and (style!=3 or self.grab==0) and paths(k,q)[p].d<min(13,paths(k,s)[p].d+3):
                    need-=1
                if need<2:continue
                for gain,cost,path,counters in programs(k,s,j,p,sites):
                    size=len(counters)
                    if size>=need or gain<threshold or t+cost+24>=400 or any(c in items for c in counters):continue
                    if style==4 and size>1:continue
                    if g==3 and self.left>3 and self.grab<2 and size>1:continue
                    optimum=min((paths(k,s)[station].d for station,v in zip(k.pots,z[4])if v>20),default=99)
                    if paths(k,s)[p].d>optimum+5 and cost/(size+1)>optimum+1:continue
                    price=cost/(size+1)-min(gain,11)*.17+1.7*(z[4][1-j]==21)
                    item=(price,-gain,path,cost,j)
                    if best is None or item<best:best=item
            if best is not None:
                _,_,path,cost,j=best
                self.queue=list(path);self.pot=j;self.enter=t;self.delay=t+cost+7
                self.count+=1
        if not self.queue:return a
        c=self.queue[0]
        if ((c in k.counters and (h==1 and items.get(c)!=3 or h!=1 and c in items))
            or (c in k.onions and h!=1) or (c in k.pots and h!=3) or h not in (1,3)):
            self.queue.clear();return a
        u=paths(k,s).get(c,FAR)
        if u.d>=90:self.queue.clear();return a
        if u.first<4 and (k.moves[s][u.first]//4==q//4 or w.blocked):
            d=paths(k,s,q//4).get(c,FAR)
            if d.d<=u.d+3:u=d
            elif w.blocked>=1:return a
        if u.first==a:return a
        a=send(e,u.first)
        trip=getattr(e,'journey29',None)
        if trip is not None:
            trip.last=trip.w.last=a
            if hasattr(trip,'actor'):trip.actor.option=-1
        for key in ('turns27','pantry27','order29','track25'):
            if hasattr(e,key):getattr(e,key).last=a
        if hasattr(e,'m25'):e.m25.last=a;e.m25.option=-1
        for key in ('festival30','standin29'):
            if hasattr(e,key):getattr(e,key).w.last=a
        return w.sent(e,a,36)
def play(e,o,old,settings):
    if e.surface24 not in settings or not catalogue(e.k):return old(e,o)
    if not hasattr(e,'ferry30'):e.ferry30=Ferry(e.k)
    return e.ferry30.move(e,o,old,settings[e.surface24])

