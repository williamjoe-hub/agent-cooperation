"""Long station occupations. Rebuild a private service route on the remaining kitchen."""
from functools import lru_cache
from dynamics import encode
from robust import journeys
from work13 import area,enact
from cross import predict
from dynamics import step

MODE=0
class History:
    def __init__(self):
        self.prev=None;self.a=4;self.n=0
        self.flat=self.ready=self.stuck=self.held=self.own=self.static=self.clash=0
        self.mutual=False;self.spin=0
        self.contact=0
        self.block=None;self.active=0;self.task=None
        self.err=[0,0,0]
        self.linger={};self.avoid=None
        self.queue=[]
        self.epoch=0
    def see(self,k,z,i):
        o=self.prev;self.prev=z
        if o is None:return
        j=1-i
        self.n+=1
        if self.active:self.active-=1
        self.flat=self.flat+1 if z[4]==o[4]else 0
        self.ready=self.ready+1 if min(z[4])==0 else 0
        self.stuck=self.stuck+1 if o[i]//4==z[i]//4 else 0
        self.static=self.static+1 if o[j]//4==z[j]//4 else 0
        self.held=self.held+1 if o[j+2]==z[j+2] else 0
        self.own=self.own+1 if o[i+2]==z[i+2] else 0
        nx=k.moves[o[i]][self.a]//4
        self.clash=self.clash+1 if nx!=z[i]//4 else 0
        self.mutual=bool(self.clash and nx!=o[j]//4)
        if self.stuck and self.a==5 and not self.own:self.spin+=1
        elif not self.stuck:self.spin=0
        if self.n<=75:
            for m in range(3):
                a=predict(k,o,j,m)
                v,_=step(k,o,*((a,self.a)if i else(self.a,a)))
                self.err[m]+=int(v!=z)
        if not self.own:self.task=None;self.queue.clear()
        if not self.held:
            self.linger.clear()
            self.active=0;self.block=None
        x=z[j]//4
        self.linger[x]=1+self.linger.get(x,0)
        if self.clash:self.contact+=1
        else:self.contact=max(0,self.contact-1)

@lru_cache(8192)
def best(k,s,b,c):
    opt=journeys(k,s,b).get(c,())
    return min(((len(m),m,f)for f,m in opt),default=None)

def jobs(k,ts,h,it,reachable):
    pots=[(p,t)for p,t in zip(k.pots,ts)if p in reachable]
    loads=[p for p,t in pots if t>20];food=[(p,t)for p,t in pots if t<=20]
    veg=k.onions+tuple(c for c,v in it if v==3)
    dish=k.plates+tuple(c for c,v in it if v==5)
    if h==1:
        out=tuple(c for c,w in it if w==9)
        if loads:out+=veg
        if food:out+=dish
    elif h==3:out=tuple(loads)
    elif h==5:out=tuple(p for p,t in food)
    else:out=k.goals
    return out,loads,food

def suggest(k,s,h,ts,it,block,last,avoid):
    paths=journeys(k,s,block)
    choices,loads,food=jobs(k,ts,h,it,paths)
    stock=dict(it)
    options=[]
    def add(c,fee=0,wait=-1):
        if c not in paths:return
        for f,m in paths[c]:
            eta=max(len(m),wait+1)
            penalty=fee(f,eta)if callable(fee) else fee
            if c==last:penalty-=2.3
            if c==avoid:penalty+=9
            if wait>=len(m):m=m[:-1]+(4,)*(wait+1-len(m))+m[-1:]
            options.append((eta+penalty,c,m))
    def onward(s,c):
        z=best(k,s,block,c)
        return z[0] if z else 60
    for c in choices:
        if h==9:add(c)
        elif h==3:add(c,2*(ts[k.pots.index(c)]-21)+.18*k.pot_cost[c])
        elif h==5:add(c,lambda f,t:min(onward(f,g)for g in k.goals),ts[k.pots.index(c)])
        elif stock.get(c)==9:add(c,-42)
        elif c in k.onions or stock.get(c)==3:
            add(c,lambda f,t:min(onward(f,p)+2.4*(ts[k.pots.index(p)]-21)for p in loads))
        else:
            add(c,lambda f,t:min(max(onward(f,p),v+1-t)+.17*min(k.link[p,g]for g in k.goals)for p,v in food)-3.4)
    if not options and h in (3,5):
        source=k.plates if h==3 else k.onions
        if any(c in paths for c in source):
            for c in k.counters:
                if c not in stock:add(c,lambda f,t:min(k.dist[v][f]for v in source))
    if options:return min(options)[1:]

def approach(k,s,h,q,v,ts,it,r):
    targets,loads,food=jobs(k,ts,h,it,k.first)
    if not targets:return
    me=s//4;other=q//4
    c=min(targets,key=lambda c:k.dist[c][s])
    if r.mutual and r.clash>=2:return 4
    if r.stuck>=9 and me!=other:
        # Change the approach side if we might be standing on the only exit.
        if r.stuck%13==9:
            options=[]
            for a,u in enumerate(k.moves[s][:4]):
                if u//4 in (me,other):continue
                for b,x in enumerate(k.moves[u][:4]):
                    if x//4 in (me,u//4,other):continue
                    if other not in (n//4 for n in k.moves[x][:4]):continue
                    options.append((k.dist[c][x],a,b,u//4))
            if options:
                _,a,b,u=min(options)
                r.queue=[(u,b)]
                return a
    return k.first[c][s]

def attempt(k,z,i,r,left):
    r.see(k,z,i)
    if left<3 or r.n<8:return
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    other=q//4
    stable=min(r.err)<.13*min(r.n,75)
    # Acute contention in an open room is outside the corridor release policy.
    if r.clash>=3 and r.mutual and area(k)==0:return 4
    if not r.active:
        if stable and r.flat<24:return
        occupied=r.static>=10 and r.held>=10 and (r.flat>=8 or r.ready>=8 or r.clash>=3)
        lingering=r.held>=25 and (r.flat>=14 or r.ready>=12)
        if MODE==1:lingering=False
        if MODE==2:
            occupied=r.static>=6 and r.held>=9 and (r.flat>=5 or r.ready>=4 or r.clash>=3)
            lingering=r.held>=19 and (r.flat>=10 or r.ready>=9)
        if not occupied and not lingering:return
        r.active=55
        r.block=other if r.static>=4 else -1
        r.task=r.avoid=None;r.queue.clear()
        r.epoch=r.n
    if r.static>=4:r.block=other
    elif r.block!=other:r.block=-1
    if r.queue:
        x,a=r.queue.pop()
        if s//4==x and k.moves[s][a]//4!=other:return a
    if r.mutual and r.clash>=2:return 4
    block=r.block
    if r.clash>=2 and r.static>=2:block=other
    job=suggest(k,s,h,ts,it,block,r.task,r.avoid)
    if job is None:return approach(k,s,h,q,v,ts,it,r)
    c,m=job
    r.task=c
    if m[0]==5 and h!=1 and c in k.counters:r.avoid=c
    return m[0]

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'station24'):e.station24=History()
    r=e.station24
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
