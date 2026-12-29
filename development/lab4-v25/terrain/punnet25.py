"""Reserve one upcoming offer at a time for a hesitant receiving cook."""
from functools import lru_cache
from dynamics import encode
from weather25 import Log
MODE=0
class Clerk(Log):
    def __init__(self):
        super().__init__()
        self.npot=self.dispatched=self.served=0
        self.heat=0
        self.low=0
        self.history=[]
        self.task=None
        self.desired=3
        self.first=0
        self.suspect=0
        self.faults=0
        self.seenplate=0
        self.take=0
        self.purpose=0
    def record(self,k,z,i):
        prev=self.prev
        self.see(k,z,i)
        if prev is None:return
        taking=z[3-i]
        if z[2+i]!=prev[2+i]:self.task=None
        self.npot+=int(any(a>b and a>20 for a,b in zip(prev[4],z[4])))
        if taking==9 and prev[3-i]==5:self.dispatched+=1
        if prev[3-i]==9 and taking==1 and prev[5]==z[5]:
            self.served+=1;self.first=self.first or self.t
        self.heat=self.heat+1 if min(z[4])==0 else 0
        self.low=self.low+1 if taking==1 and z[5]else 0
        self.seenplate=self.seenplate+1 if any(a==5 and c in k.bridge for c,a in z[5])else 0
        if self.t>=7:
            threshold=max(2,.137*self.t)
            self.suspect|=int(min(self.fail)>=threshold)
            if self.suspect and min(self.fail)<.091*self.t and self.t>=25:self.suspect=0
        if self.heat>=17 or self.peer_hand>=24 and taking in (3,9) or self.dry>33:self.faults+=1
        self.take+=int(prev[3-i]==1 and taking in (3,5))
@lru_cache(16)
def spare(k):
    return tuple(c for c in k.counters if c not in k.bridge and any(s in k.feed for s in k.dist[c]))
def worker(k,z,i,r,h,mode):
    if not r.suspect:return
    if mode==5 and not r.faults:return
    if mode==6 and not (r.heat>=12 or r.peer_hand>=18 or r.dry>=22 or r.purpose):return
    if mode==6:r.purpose=1
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L=k.dist,k.link
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    ready=[(p,t)for p,t in zip(k.pots,ts)if t<=20]
    raw=[(p,t)for p,t in zip(k.pots,ts)if t>20]
    stock=dict(it)
    plates=[c for c in k.bridge if stock.get(c)==5]
    veg=[c for c in k.bridge if stock.get(c)==3]
    vacancy=[c for c in k.bridge if c not in stock]
    hidden=[c for c in spare(k)if c not in stock]
    number=sum(t-20 for p,t in raw)
    incoming=v==3 and any(t==21 for _,t in raw)
    missing=len(ready)-len(plates)-(v==5)
    shortage=missing>0 or incoming and missing==0 and mode in (1,2,4,5,6)
    demand=number-len(veg)-(v==3)
    plate=(shortage and (min(ts)<=16 or not raw or mode in (1,2,4,5,6)))
    strict=mode in(0,1,4,5,6)
    desired=5 if plate else 3
    pending=v==9 and r.peer_hand>=9
    blocked=not raw or bool(ready) and (min(ts)<=9 and v==1 and bool(plates) or h<=32)
    maxstock=1 if strict else 2
    if mode in (1,4,5,6)and ready and missing<=0 and v==1:maxstock=0
    if mode in (4,5,6)and v in (5,9):maxstock=0
    if h<=30 and ready:maxstock=0
    def act(c,idle=False):
        move=k.first[c][s]
        return 4 if idle and move==5 else move
    def closest(cells):return min(cells,key=lambda c:d[c][s])
    def clear(cells,target):
        return min(cells,key=lambda c:d[c][s]+L[c,target])
    if u==1:
        if r.heat>=9 and v==1 and veg and plates:return act(closest(veg))
        if plate:
            if mode in(4,5,6)and len(plates)>=1:return 4
            return act(b)
        if r.heat>=24 and v==1 and r.seenplate>21 and plates:
            p=max(plates,key=lambda c:d[c][q])
            if vacancy and min(d[c][q]for c in vacancy)+2<d[p][q]:
                r.task=None
                return act(p)
        if demand>0 and len(veg)<maxstock and not blocked and h>28:return act(o)
        if not plates and v not in (5,9) and (ready or incoming):return act(b,True)
        if not ready and raw and h>28:return act(o,True)
        return 4
    if u==3:
        if (plate and (veg or not raw)or r.heat>=9 and plates and v==1 or not vacancy) and hidden:
            return act(clear(hidden,b if plate else o))
        if not vacancy:return 4
        live=len(veg)<maxstock and not blocked and not pending
    else:
        if not vacancy:
            if hidden:return act(clear(hidden,o))
            return 4
        live=True
    active=ready if u==5 else raw
    if not active:active=[(p,t)for p,t in zip(k.pots,ts)]
    weight=(.9,1.1,.85,.8,1.2,1.15,1.1)[mode]
    nearest=min(active,key=lambda p:(p[1],d[p[0]][q]))[0]
    def price(c):
        prep=d[c][s]
        visit=d[c][q]
        if v==9:visit=d[g][q]+L[g,c]
        elif v==5 and ready:visit=min(max(d[p][q],t+1)+L[p,g]+L[g,c]for p,t in ready)
        elif v==3 and raw:visit=min(d[p][q]+L[p,c]+1.4*(t-21)for p,t in raw)
        next_source=o if u==5 else (b if incoming or min(ts)==21 and not ready else o)
        if u==3:
            downstream=min(L[c,p]+1.8*(t-21)+.13*L[p,g]for p,t in active)
        else:
            downstream=min(L[c,p]+.38*L[p,g]+.36*max(0,t-max(prep,visit)-L[c,p])for p,t in active)
        return .66*max(prep,visit)+.28*prep+.32*visit+.38*L[c,next_source]+weight*downstream
    if r.task not in vacancy:r.task=min(vacancy,key=price)
    return act(r.task,not live)
def choose(e,o,old):
    k=e.k;i=e.role
    if not k.bridge:return old(e,o)
    z=encode(k,o)
    if z[i]not in k.feed:return old(e,o)
    if not hasattr(e,'punnet25'):e.punnet25=Clerk()
    r=e.punnet25
    r.record(k,z,i)
    a=worker(k,z,i,r,o['remaining'],MODE)
    return r.send(e,o,old,a)
