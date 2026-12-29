"""Short, reversible recovery of stalled work on connected unfamiliar boards."""
from functools import lru_cache
from dynamics import encode,step
from work13 import area,enact
from robust import journeys
from cross import predict
MODE=0

class Log:
    def __init__(self):
        self.prev=None
        self.a=4
        self.n=self.hold=self.their=self.here=self.frozen=self.flat=self.clash=0
        self.count=self.active=self.cooldown=self.hits=self.cases=self.dry=0
        self.slots={}
        self.queue=[]
        self.choice=None
        self.ignore=None
        self.block=None
        self.releases={}
        self.err=[0,0,0]
        self.stable=False
        self.mutual=False
    def see(self,k,z,i):
        o=self.prev
        self.prev=z
        if o is None:return
        j=1-i
        self.n+=1
        self.cooldown=max(0,self.cooldown-1)
        self.active=max(0,self.active-1)
        self.hold=self.hold+1 if o[i+2]==z[i+2] else 0
        self.their=self.their+1 if o[j+2]==z[j+2] else 0
        self.here=self.here+1 if o[i]//4==z[i]//4 else 0
        self.frozen=self.frozen+1 if o[j]//4==z[j]//4 else 0
        self.flat=self.flat+1 if o[4]==z[4] else 0
        loaded=any(x>20 and y<x for x,y in zip(o[4],z[4]))
        served=any(o[p]==9 and z[p]==1 for p in (2,3)) and not any(h==9 for c,h in z[5])
        event=loaded or served or any(o[p]==5 and z[p]==9 for p in (2,3))
        self.dry=0 if event else self.dry+1
        if o[i+2]!=z[i+2]:
            self.choice=None
            self.queue.clear()
        if event:
            self.slots.clear()
            self.queue.clear()
            self.choice=None
            self.ignore=None
            if self.active:
                self.active=0
                self.cooldown=5
        pair=z[i]//4,z[j]//4
        self.count=self.slots[pair]=self.slots.get(pair,0)+1
        wanted=k.moves[o[i]][self.a]//4
        self.clash=self.clash+1 if wanted!=z[i]//4 else 0
        self.mutual=bool(self.clash and wanted!=o[j]//4)
        if o[j]//4!=z[j]//4:
            self.ignore=None
            self.block=None
            edge=o[j]//4,z[j]//4
            self.releases[edge]=1+self.releases.get(edge,0)
        if self.n<=52:
            for m in range(3):
                b=predict(k,o,j,m)
                nxt=step(k,o,*((b,self.a)if i else(self.a,b)))[0]
                self.err[m]+=int(nxt[j]!=z[j] or nxt[j+2]!=z[j+2])
            self.stable=self.n>=12 and min(self.err)<self.n*.135

def trigger(k,z,i,l,h):
    if l.active:return True
    if h<7 or l.cooldown or l.n<10:return False
    if l.stable and l.flat<34:return False
    if MODE%10==1:
        ok=l.flat>=14 and (l.hold>=8 or l.count>=3) or l.dry>=24
    elif MODE%10==2:
        ok=l.flat>=29 or l.dry>=35 and l.hold>=19
    elif MODE%10==3:
        ok=l.flat>=26 and (l.hold>=14 or l.their>=21 or l.count>=5) or l.dry>=43
    elif MODE%10==4:
        ok=l.flat>=37 and (l.hold>=16 or l.their>=21 or l.count>=5) or l.dry>=55
    elif MODE%10==5:
        ok=l.mutual and l.clash>=2
    elif MODE%10==6:
        ok=l.flat>=13 and (l.here>=5 or l.their>=12 or l.count>=4) or l.dry>=26
    else:
        ok=l.flat>=19 and (l.hold>=11 or l.their>=15 or l.count>=4) or l.dry>=30
    if ok:
        l.active=67
        l.cases+=1
        l.queue.clear()
        l.choice=None
        return True
    return False

@lru_cache(4096)
def reach(k,s,block,c):
    options=journeys(k,s,block).get(c)
    return min((len(m),m,f)for f,m in options)if options else None

def pick(k,z,i,l,block):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    stock=dict(it)
    work=[(c,t)for c,t in zip(k.pots,ts)if t>20]
    food=[(c,t)for c,t in zip(k.pots,ts)if t<=20]
    options=[]
    d=k.dist
    def add(c,fee=0):
        r=reach(k,s,block,c)
        if r is None:return
        duration,m,f=r
        price=duration+(fee(f,duration) if callable(fee) else fee)
        if c==l.choice:price-=1.7
        options.append((price,c,m))
    if h==9:
        for c in k.goals:add(c)
    elif h==3 and work:
        for c,t in work:
            add(c,3.3*(t-21)+.22*k.pot_cost[c])
    elif h==5 and food:
        for c,t in food:
            add(c,lambda f,n:max(0,t+1-n)+.8*min(d[g][f]for g in k.goals))
    elif h==1:
        for c,w in it:
            if w==9 and c!=l.ignore:add(c,-45)
        if food:
            for c in k.plates+tuple(c for c,w in it if w==5):
                def service(f,n):
                    via=min(max(t+1-n,d[p][f])+.33*min(k.link[p,g]for g in k.goals) for p,t in food)
                    partner=v==5 and l.their<=17 and len(food)==1
                    return via-10.5+13*partner
                add(c,service)
        if work:
            for c in k.onions+tuple(c for c,w in it if w==3):
                add(c,lambda f,n:min(d[p][f]+2.*(t-21)for p,t in work))
    if not options and h!=1:
        if block!=-1 and (h==9 or h==3 and work or h==5 and food) and l.frozen<12:
            return None
        stations=k.onions if h==5 or not food else k.plates
        for c in k.counters:
            if c not in stock:
                add(c,lambda f,n:min(d[p][f]for p in stations))
    if not options:return None
    _,c,m=min(options)
    return c,m

def transit(k,z,i,l,c,a):
    s,q,h,v=z[i],z[1-i],z[i+2],z[3-i]
    x,y=s//4,q//4
    moves=k.moves[s]
    if l.mutual and a==l.a:return 4
    if a>=4 or moves[a]//4!=y:return a
    if l.clash>=2:
        # When a dispenser is occupied, wait for the first usable opening.
        # If a second approach exists, rotate so the partner can leave.
        opts=[]
        for b,n in enumerate(moves[:4]):
            u=n//4
            if u==x or u==y:continue
            for d,p in enumerate(k.moves[n][:4]):
                t=p//4
                if t==u or t==x or t==y:continue
                if y not in (m//4 for m in k.moves[p][:4]):continue
                penalty=l.releases.get((y,t),0)+.4*l.slots.get((t,y),0)
                opts.append((penalty,b,u,d))
        if opts and (l.clash==3 or l.clash%7==5):
            _,b,u,d=min(opts)
            l.queue=[(u,d)]
            return b
        if l.clash%9==6 and (v==9 or l.frozen>=12 or l.their<10 and h!=9):
            good=[(l.slots.get((m//4,y),0),b,m//4)for b,m in enumerate(moves[:4])if m//4 not in(x,y)]
            if good:
                _,b,u=min(good)
                l.queue=[(u,4)]
                return b
    return a

def action(k,z,i,l,horizon):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if l.queue:
        x,a=l.queue.pop()
        if x==s//4 and k.moves[s][a]//4!=q//4:return a
        l.queue.clear()
    block=q//4 if l.frozen>=4 or l.clash>=1 or k.ring else -1
    q0=pick(k,z,i,l,block)
    if q0 is None:q0=pick(k,z,i,l,-1)
    if q0 is None:return 4
    c,path=q0
    l.choice=c
    a=path[0]
    if a==5:
        if h==5 and c in k.pots and ts[k.pots.index(c)]>0:return 4
        if h==9 and c in k.counters:l.ignore=c
        return a
    return transit(k,z,i,l,c,a)

def response(k,z,i,h,l):
    l.see(k,z,i)
    if not trigger(k,z,i,l,h):return
    l.hits+=1
    return action(k,z,i,l,h)

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'aisle24'):e.aisle24=Log()
    l=e.aisle24
    u=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=old(e,obs) if u is None else enact(e,u)
    return l.a

