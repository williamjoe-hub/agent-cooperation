"""Put time on cooking, delivery and alternate access paths for a blocked or idle teammate."""
from functools import lru_cache
from dynamics import step, encode
from robust import journeys
from work13 import enact
from cross import predict

INF=8192
@lru_cache(32768)
def via(k,block,s,first,second):
    # Keep one shortest route to each final pose. The pose matters on a loop.
    out={}
    if first:
        legs=[(x,r,c)for c in first for x,r in journeys(k,s,block).get(c,())]
    else:
        legs=((s,(),-1),)
    for x,r,c in legs:
        for g,t in journeys(k,x,block).get(second,()):
            a=r+t
            if g not in out or len(a)<len(out[g][0]):out[g]=(a,c)
    return tuple((g,t,c)for g,(t,c)in out.items())

@lru_cache(12288)
def delivery(k,block,s):
    pool={}
    for g in k.goals:
        for y,r in journeys(k,s,block).get(g,()):
            if y not in pool or len(r)<len(pool[y]):pool[y]=r
    return tuple(pool.items())

@lru_cache(16384)
def loadlegs(k,block,s,j):
    return via(k,block,s,k.onions,k.pots[j])

@lru_cache(16384)
def servelegs(k,block,s,j):
    a=[]
    for y,r,c in via(k,block,s,k.plates,k.pots[j]):
        for g,t in delivery(k,block,y):
            a.append((g,r,t))
    return tuple(a)

def after(t,n):
    return t if t>20 else max(0,t-n)
def stove(ts,j,x,n):
    if len(ts)==1:return (x,)
    return (after(ts[0],n),x) if j else (x,after(ts[1],n))
def feed(ts,j,n):
    return stove(ts,j,19 if ts[j]==21 else ts[j]-1,n)

@lru_cache(131072)
def future(k,b,s,ts,left):
    if left==0:return 0
    best=INF
    for j,u in enumerate(ts):
        if u>20:
            for y,p,c in loadlegs(k,b,s,j):
                n=len(p)
                val=n+future(k,b,y,feed(ts,j,n),left)
                if val<best:best=val
        else:
            for g,r,t in servelegs(k,b,s,j):
                n=max(len(r),u+1)+len(t)
                val=n+future(k,b,g,stove(ts,j,23,n),left-1)
                if val<best:best=val
    return best

def options(k,b,s,h,ts,it,n,ignore=-1):
    # Each option includes a complete delivery or a filled spot in one pot.
    if h==9:
        for y,r in delivery(k,b,s):
            dt=len(r)
            later=tuple(after(u,dt)for u in ts)
            yield dt+future(k,b,y,later,max(n-1,0)),dt,0,r,-1,-1
        return
    if h==1:
        for p,v in it:
            if v==9:
                for y,r in journeys(k,s,b).get(p,()):
                    for g,t in delivery(k,b,y):
                        dt=len(r)+len(t);later=tuple(after(u,dt)for u in ts)
                        yield dt+future(k,b,g,later,n-1),dt,-2,r+t,p,-1
    for j,u in enumerate(ts):
        if u>20 and h in (1,3):
            ys=tuple(p for p,v in it if v==3 and p!=ignore)
            for y,r,c in via(k,b,s,()if h==3 else k.onions+ys,k.pots[j]):
                dt=len(r)
                yield dt+future(k,b,y,feed(ts,j,dt),n),dt,1,r,c,j
        if u<=20 and h in (1,5):
            ys=tuple(p for p,v in it if v==5 and p!=ignore)
            for y,r,c in via(k,b,s,()if h==5 else k.plates+ys,k.pots[j]):
                if len(r)<=u:r=r[:-1]+(4,)*(1+u-len(r))+(5,)
                for g,t in delivery(k,b,y):
                    dt=len(r)+len(t)
                    yield dt+future(k,b,g,stove(ts,j,23,dt),n-1),dt,0,r+t,c,j

def emptyhands(k,b,s,h,ts,it,n):
    cells=journeys(k,s,b)
    stock=dict(it)
    for c in k.counters:
        if c in stock:continue
        for y,r in cells.get(c,()):
            times=tuple(after(u,len(r))for u in ts)
            f=future(k,b,y,times,n)
            yield len(r)+f,len(r),2,r,c,-1

@lru_cache(32768)
def choose_local(k,b,s,h,ts,it,n,ignore):
    ans=min(options(k,b,s,h,ts,it,n,ignore),default=None)
    if (not ans or ans[0]>=INF)and h in (3,5):
        drop=min(emptyhands(k,b,s,h,ts,it,n),default=None)
        if drop is not None and (ans is None or drop[0]<ans[0]):ans=drop
    return ans

class Traffic:
    def __init__(self):
        self.prev=None;self.move=4;self.t=0
        self.err=[0,0,0];self.hits=[0,0,0]
        self.still=self.held=self.clash=self.dry=self.since=self.same=self.lock=self.slow=0
        self.latest=self.sold=self.dropped=self.takes=0
        self.held_long=self.repeated=self.idle=self.turn=0
        self.hist=[];self.positions={};self.count={}
        self.shelf=-1;self.last=-1
        self.expires=self.recover=self.mode=self.A=self.epoch=0
        self.seq=[];self.blk=-1;self.pos=None;self.other=None;self.target=None
        self.pred={}
    def observe(self,k,z,i):
        o=self.prev
        self.prev=z
        if o is None:return
        self.t+=1
        j=i^1
        cell=o[j]//4;now=z[j]//4
        self.still=self.still+1 if now==cell else 0
        self.same=self.same+1 if z[i]//4==o[i]//4 else 0
        self.held=self.held+1 if z[j+2]==o[j+2] else 0
        self.dry=self.dry+1 if z[4]==o[4]else 0
        self.lock=self.lock+1 if 0 in z[4]else 0
        self.clash=self.clash+1 if k.moves[o[i]][self.move]//4!=z[i]//4 else 0
        self.slow=max(0,self.slow-1)+(4 if self.clash else 0)
        self.since+=1;self.held_long+=int(now==cell)
        self.last=self.last+1 if (o[i+2],o[4],o[5])==(z[i+2],z[4],z[5])else 0
        if o[j+2]!=z[j+2]:
            h=o[j+2];v=z[j+2]
            spot=cell+(-k.w,k.w,1,-1)[o[j]%4]
            if h==3 and spot in k.pots:self.hits[0]+=1;self.since=0
            if v==9:self.hits[1]+=1;self.since=0
            if h==9 and spot in k.goals:self.hits[2]+=1;self.since=0
            if h==9 and spot in k.counters:self.dropped+=1
            if h==1:self.takes+=1
        if o[i+2]!=z[i+2]:
            spot=o[i]//4+(-k.w,k.w,1,-1)[o[i]%4]
            self.shelf=spot if spot in k.counters and o[i+2]!=1 else -1
        if self.t<72 or self.t%5==0:
            self.epoch+=1
            for g in range(3):
                a=predict(k,o,j,g)
                y,_=step(k,o,*((a,self.move)if i else(self.move,a)))
                if (y[j],y[j+2])!=(z[j],z[j+2]):self.err[g]+=1
        self.hist.append(now);self.positions[now]=self.positions.get(now,0)+1
        if len(self.hist)>21:self.positions[self.hist[-22]]-=1
        self.repeated=self.positions[now]
        self.idle=max(self.positions.values())
        arrivals=self.pred.setdefault((o[j],o[j+2]),{})
        arrivals[now]=arrivals.get(now,0)+1
        self.turn=self.turn+1 if o[2:]==z[2:] else 0

def engage(r,k,z,i,variant):
    if r.t<9:return False
    a,b,c=r.hits
    weak=not (a+b+c) or (a+2*c)*28<r.t
    strict=min(r.err)<.105*r.epoch
    q=z[1-i]
    if r.mode:
        if r.since==0:
            r.mode=0
            return False
        if r.t>=r.expires and r.since<35 and r.dry<18 and r.held<17:
            r.mode=0
            return False
        if not weak and r.held==0 and r.since<15:
            r.mode=0
            return False
        return True
    if strict and r.held<33:return False
    parked=r.still>=10 and r.held>=10 and (r.clash or r.dry>=7 or r.lock>=8)
    slow=r.since>=23 and r.held>=17 and (r.dry>=10 or r.lock>=10 or weak)
    stuck=r.since>=19 and (r.slow>=10 or r.same>=10 or r.turn>=18) and r.held>=10
    live=r.t>=54 and r.since>=22 and weak
    if variant==1:
        slow=r.since>=35 and r.held>=24 and (r.dry>=10 or r.lock>=8)
        live=stuck=False
    elif variant==2:
        slow=r.held>=16 and r.since>=18 and weak
        live=r.t>=41 and r.since>=18 and weak
    elif variant==3:
        parked=r.still>=12 and r.held>=12 and (r.dry>=9 or r.lock>=7)
        live=stuck=slow=False
    if not (parked or slow or stuck or live):return False
    r.expires=r.t+49;r.mode=1;r.seq=[]
    return True

def attempt(e,z,traffic,horizon,variant):
    k=e.k;i=e.role;r=traffic
    if not engage(r,k,z,i,variant):return
    q=z[i^1];s=z[i];g=z[3-i];h=z[i+2];ts=z[4];it=z[5];block=q//4
    b=block if r.still>=5 or (r.repeated>=12 and r.still>=2) else -1
    if r.seq and r.pos!=z:return reset_and_choose(e,z,r,horizon,variant,b)
    if r.seq and (b==r.blk or b<0)and not r.clash:
        a=r.seq[0]
        if k.moves[s][a]//4!=block:
            r.seq.pop(0)
            r.pos,_=step(k,z,*((4,a) if i else (a,4)))
            return a
    return reset_and_choose(e,z,r,horizon,variant,b)

def reset_and_choose(e,z,r,horizon,variant,b):
    k=e.k;i=e.role
    s,q,h,g,ts,it=z[i],z[i^1],z[i+2],z[3-i],z[4],z[5]
    block=q//4
    r.seq=[]
    n=3 if horizon>=90 and variant!=4 else 2 if horizon>=43 else 1
    if b>=0 and r.still<8:n=min(n,2)
    def plan(b,n):
        while n>0:
            ans=choose_local(k,b,s,h,ts,it,n,r.shelf)
            if ans and ans[0]<INF:return ans
            n-=1
    ans=plan(b,n)
    if not ans and b>=0:
        b=-1;ans=plan(b,n)
    if ans is None:return
    r.blk=b
    route=ans[3]
    a=route[0]
    arrivals=r.pred.get((q,g),{})
    dest=k.moves[s][a]//4
    if dest==block or (r.clash and r.still<=2 and arrivals.get(dest,0)>sum(arrivals.values())*.48):
        if r.clash>=1 or r.repeated>=4 or r.slow>=4:
            alt=plan(block,1)
            if alt and (alt[0]<=ans[0]+16 or r.clash>=3):
                r.blk=block;route=alt[3];a=route[0]
            elif r.clash>=2 or r.same>=4:
                return
    if r.same>=9 and a!=4 and r.dry>=8:return
    r.seq=list(route[1:])
    r.pos,_=step(k,z,*((4,a)if i else(a,4)))
    return a

def take(e,o,orig,last,mode):
    if not hasattr(e,'traffic24'):e.traffic24=Traffic()
    w=e.traffic24;k=e.k
    z=encode(k,o);w.observe(k,z,e.role)
    u=attempt(e,z,w,o['remaining'],mode)
    if u is not None:
        e.uses24=getattr(e,'uses24',0)+1
        w.move=enact(e,u)
    else:w.move=last.choose(e,o,orig)
    return w.move

