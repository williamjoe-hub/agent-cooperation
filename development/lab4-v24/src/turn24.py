"""Release a single occupied service square by changing the visible staging area.
The exploratory sequences run only after a prolonged lack of useful progress.
"""
from functools import lru_cache
from robust import journeys
from exit24 import towards, path
from decide24 import commit

@lru_cache(128)
def geometry(k):
    delta=(-k.w,k.w,1,-1)
    faces=lambda thing:tuple(sorted({c+d for c in thing for d in delta if c+d in k.floor}))
    only={}
    for label,things in (('onion',k.onions),('plate',k.plates),('pot',k.pots),('exit',k.goals)):
        a=faces(things)
        if len(a)==1:only[a[0]]=label
    shelves=tuple(c for c in k.counters if faces((c,)))
    return only,shelves

class Access:
    def __init__(self):
        self.here=-1;self.stand=self.free=self.look=self.phase=0
        self.failures={};self.prev=None;self.stop=0;self.stationary=0
        self.anchor=-1;self.busy=0;self.skip=0
        self.held=1;self.ready=0;self.before=0
    def tick(self,k,i,z):
        q=z[i^1]//4;g=z[3-i]
        self.stationary=self.stationary+1 if q==self.here else 1
        key=q,g,tuple(max(p,20)for p in z[4])
        self.stand=self.stand+1 if key==self.prev else 1
        self.prev=key;self.here=q
        self.free=max(0,self.free-1);self.busy=max(0,self.busy-1)

def service(k,z,i,a,mode):
    """Search for an accessible alternate dispenser or an empty approach."""
    only,counters=geometry(k)
    s,q,h,g,ts,it=z[i],z[i^1],z[2+i],z[3-i],z[4],z[5]
    a.tick(k,i,z)
    b=q//4;access=only.get(b)
    plate=tuple(c for c,v in it if v==5)
    onion=tuple(c for c,v in it if v==3)
    stock=dict(it)
    empty=tuple(c for c in counters if c not in stock)
    def reach(cells):
        u=path(k,s,cells,b)[1]
        if u is None:u=path(k,s,cells,-1)[1]
        return u
    def hold(cell):
        return towards(k,s,cell,b)
    def supply():
        if h==9:return reach(k.goals)
        if max(ts)>20:
            if h==3:return reach(tuple(c for c,p in zip(k.pots,ts)if p>20))
            if h==1:return reach(k.onions+onion)
            return reach(empty)
        if h==5:
            u=reach(tuple(c for c,p in zip(k.pots,ts)if p==min(ts)))
            return 4 if u==5 and min(ts) else u
        if h==1:return reach(k.plates+plate)
        return reach(empty)
    if a.free and b!=a.anchor:
        if a.before==1 and h==1 or a.before in (3,5) and h==a.before or a.free>=7:
            return supply()
        a.free=0
    if h==9 and access!='exit':return
    if not access:return
    if access=='pot':
        if g==5 and 0<min(ts)<=20:return
        if g==9 and a.stand<16:return
        limit=(8 if mode!=2 else 5) if g!=5 or min(ts)>20 else 12
    elif access=='onion':
        if h==3 or max(ts)<=20 or 0 in ts and not g==9:return
        if len(onion):return
        limit=13
    elif access=='plate':
        if h==5 or min(ts)>20 or min(ts)>12 or plate:return
        limit=15
    elif access=='exit':
        if h!=9:return
        limit=11
    if a.stand<limit:return
    if a.stand==limit or not a.free or a.anchor!=b:
        a.phase=a.failures.get(b,0)
        a.failures[b]=a.phase+1
        a.look=0
    a.look+=1;a.anchor=b;a.free=9;a.before=h
    n=a.look-1
    # Opposite shelf in kitchens with a single approach to the pot.
    edges=[u for u in k.moves[q][:4] if u//4!=b]
    adjacent=sorted(set(v//4 for v in edges))
    if not adjacent:return
    if access=='pot' and len(k.pots)==1:
        c=b+2*(b-k.pots[0])
        if c in counters:
            counter_plate=stock.get(c)==5
            if n%57<43 or mode==1:
                if not counter_plate:
                    if c in stock:
                        if h==1:return reach((c,))
                        return reach(empty)
                    if h==3:return reach(tuple(x for x in empty if x!=c))
                    if h==5:return reach((c,))
                    return reach(plate+k.plates)
                if h==1 and n%16<4 and max(ts)>20:return reach(k.onions+onion)
                if h==3 and n%16>11 and empty:return reach(empty)
                if n%16<8:
                    targets=tuple(t for t in adjacent if t!=b+(b-k.pots[0]))
                    if targets:return hold(targets[(n//4)%len(targets)])
                t=(b+b-k.pots[0])
                if s//4==t:return (0,1,2,3)[(n//2)%4]
                return hold(t)
            if counter_plate:
                if h==1:return reach((c,))
                return reach(empty)
    # On a narrow turn, free the approach having the largest unobstructed exit.
    if access=='pot':
        phase=(n//7+a.phase)%7
        if phase==2:
            if h!=1:return reach(empty)
            return reach(k.plates+plate) if n%2==0 else reach(k.onions+onion)
        if phase in (0,3,5) and h==3 and empty:
            return reach(empty)
        if phase==1 and h==1 and not plate:return reach(k.plates)
        t=adjacent[(phase+mode)%len(adjacent)]
        if s//4==t and n%7<5:
            return (-k.w,k.w,1,-1).index(b-t)
        return hold(t)
    if access in ('onion','plate'):
        phase=(n//10+a.phase)%6
        if phase==0:
            if h==1:return reach(k.plates if access=='onion' else k.onions)
            if h==5 and min(ts)<=20:return supply()
        if phase in (0,1,4):
            if h!=1 and phase==1:return reach(empty)
            t=adjacent[(phase+a.phase)%len(adjacent)]
            return hold(t)
        if phase==3:
            if h!=1 and empty:return reach(empty)
            return reach(k.plates if access=='onion' else k.onions)
        free=tuple(f for f in k.floor if f!=b and (abs(f//k.w-b//k.w)+abs(f%k.w-b%k.w))>=3)
        if free:return hold(free[(n//4+3*a.phase+mode)%len(free)])
    return

def play(e,o,prior,mode=0):
    if not hasattr(e,'access24'):e.access24=Access()
    a=e.access24
    s=e.sense24
    v=service(e.k,s.previous,e.role,a,mode)
    if v is not None and (min(s.loss)>.105*s.n or a.stand>=26 or a.free and a.failures.get(a.anchor,0)>1):
        e.hits24=getattr(e,'hits24',0)+1
        return commit(e,v)
    return prior()
