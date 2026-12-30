"""Repair a stalled pass in a split kitchen by testing short, visible work exchanges."""
from collections import Counter,deque
from option25 import paths
from dynamics import encode

class Clerk:
    def __init__(self,k,i,opening,style,delay):
        self.style,self.delay=style,delay
        self.supply=opening[i] in k.feed
        self.i=i;self.j=i^1;self.k=k
        self.d=(-k.w,k.w,1,-1)
        self.hist=deque(maxlen=32)
        self.last=0;self.until=-1;self.stop=-1;self.tries=0
        self.pos=-1;self.slot=-1;self.wins=0;self.total=0
        self.old=opening
    def detect(self,z,t):
        i,j,k=self.i,self.j,self.k
        s=z[j];w=s//4;c=w+self.d[s%4]
        self.hist.append((w,c,z[j+2]))
        served=self.old[2]==9 and z[2]==1 or self.old[3]==9 and z[3]==1
        filled=any((a>20 and b<a) or (not a and b) for a,b in zip(self.old[4],z[4]))
        if served:self.wins+=1
        if served or filled:
            self.until=-1;self.last=t;self.tries=0
        self.old=z
        if t<self.until:
            # Leave the partner alone as soon as it starts making its way to the pot.
            if abs(w%k.w-self.pos%k.w)+abs(w//k.w-self.pos//k.w)>2 and self.begin+2<t:
                self.until=-1;self.stop=t+7
            else:return True
        if t<self.stop or t-self.last<self.delay+min(self.wins,1)*17 or t>384:return False
        count=Counter(p[0]for p in self.hist)
        best,n=count.most_common(1)[0]
        if n<max(14,min(self.delay-3,21)) or best!=w:return False
        if self.style in (0,4) and self.wins:return False
        slot=Counter(p[1]for p in self.hist if p[0]==w and p[1]in k.bridge)
        if slot:self.slot=slot.most_common(1)[0][0]
        else:
            if self.style==0:return False
            self.slot=min(k.bridge,key=lambda f:paths(k,s)[f].d)
        self.pos=w;self.begin=t;self.tries+=1
        self.until=t+(16 if self.style in(1,4)else 11);self.stop=self.until+8
        self.key=(self.tries-1+(1 if self.style==3 else 0))%4
        self.total+=1
        return True
    def select(self,z,t):
        i,j,k=self.i,self.j,self.k
        p,e=z[i],z[j];u,v=z[2+i],z[2+j];s=z[4]
        at=paths(k,p);peer=paths(k,e)
        items=dict(z[5])
        slot=self.slot
        ready=min(s);want=int(any(v>20 for v in s))
        def get(pool,fn=lambda c:0):
            return min(pool,key=lambda c:at[c].d+fn(c),default=None)
        def go(c):
            if c is not None and c in at:return at[c].first
        b=k.bridge
        rack=items.get(slot,0)
        if not self.supply:
            if u==9:return go(get(k.goals))
            if u==3 and want:
                return go(get((c for c,n in zip(k.pots,s)if n>20),lambda c:1.25*s[k.pots.index(c)]))
            if u==5 and ready<=20:
                target=get((c for c,n in zip(k.pots,s)if n<=20),lambda c:max(0,s[k.pots.index(c)]+1-at[c].d))
                return go(target)
            if u==1:
                good=[c for c,value in items.items()if c in at and (value==9 or value==3 and want or value==5 and ready<=20)]
                if good:return go(get(good,lambda c:-12 if items[c]==9 else -6 if items[c]==5 and ready<=6 else -4 if c==slot else 0))
                if rack and v!=1:return go(slot)
        # A full pass and a held item prevent a drop. Clear the pass, even
        # when another object of that kind is already available elsewhere.
        if u==1 and rack and (v!=1 or not self.key):
            return go(slot)
        if u!=1:
            if not rack and self.key in (0,2) and (u!=v or self.key==2):
                return go(slot)
            free=[c for c in b if c not in items and c!=slot]
            if free:
                c=get(free,lambda f:peer[f].d*(.58 if self.key in(0,3)else -.22))
                return go(c)
            return go(get(c for c in k.counters if c not in items and c in at and c not in b))
        if self.supply:
            if self.key==3 and t-self.begin<5:
                return self.signal(p,t)
            priority=5 if ready<=20 and v!=5 else 3
            if self.key==2 and v==priority:priority=8-priority
            if rack and v==1 and self.key==1:return go(slot)
            return go(get(k.onions if priority==3 else k.plates))
        return self.signal(p,t)
    def signal(self,p,t):
        k=self.k
        ends=sorted(k.bridge,key=lambda c:paths(k,p)[c].d)
        k0=(self.key+(t-self.begin)//4)%4
        if k0==0:c=self.slot
        elif k0==1:c=ends[-1]
        elif k0==2:c=ends[0]
        else:c=(k.goals if not self.supply else k.plates)[0]
        a=paths(k,p)[c].first
        if a==5:return 4 if k0!=0 else 5
        return a
def play(e,o,old,style,delay,side):
    base=old(e,o)
    if e.active:return base
    k=e.k;i=e.role;z=encode(k,o)
    if not hasattr(e,'remedy30'):
        e.remedy30=Clerk(k,i,z,style,delay)
    a=e.remedy30
    if side==1 and not a.supply or side==2 and a.supply:return base
    if a.detect(z,o['step']):
        move=a.select(z,o['step'])
        if move is not None and move!=base:
            from rescue27 import send
            return send(e,int(move))
    return base
