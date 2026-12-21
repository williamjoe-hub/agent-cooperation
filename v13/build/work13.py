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
def decide(r,k,z,i,h,mode):
    s,q,x,y,ts,loose=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    block=q//4
    if r.stack:
        pose,hand,m=r.stack[-1]
        if (pose,hand)==(s,x)and k.moves[s][m]//4!=block:
            r.stack.pop()
            return m
        r.stack.clear()
    pots=dict(zip(k.pots,ts))
    openpots=[p for p in k.pots if pots[p]>20]
    busy=[p for p in k.pots if pots[p]<=20]
    stock=dict(loose)
    d=k.dist
    supply=k.onions+tuple(c for c,v in loose if v==3)
    bowls=k.plates+tuple(c for c,v in loose if v==5)
    goals=k.goals
    immediate=min(ts)
    bad=r.hand>=18 or r.events<.075*r.n or r.since>=51
    only=mode in (1,4)
    both=mode in (2,5)
    peer_serves=(y==5 and (not bad or r.hand<14))or (y==1 and not bad and r.jobs[1]>r.jobs[0]*.32)
    avoid=block if r.static>=3 or r.reps or r.carry>11 or k.ring else -1
    cache=[]
    def add(g,penalty,post=lambda w:0.,eta=0):
        for dur,path,w in track(k,s,-1,g):
            price=max(dur,eta)+penalty+post(w)
            if avoid>=0 and k.moves[s][path[0]]//4==block:price+=6
            cache.append((price,dur,path,g))
    if x==9:
        for g in goals:add(g,0.)
    elif x==3 and openpots:
        for g in openpots:add(g, (pots[g]-21)*(6 if only else 9)+(.9 if both else .28)*k.pot_cost[g])
    elif x==5 and busy:
        for g in busy:add(g,.1*pots[g],lambda w:min(d[c][w] for c in goals)*.85,pots[g]+1)
    elif x==1:
        for c,v in loose:
            if v==9:add(c,-45)
        need=bool(busy)
        if need:
            nextplate=min((d[c][s]+k.link[c,g] for g in busy for c in bowls))
            if y==5 and len(busy)==1 and r.hand<22 and openpots:need=False
            elif openpots and h>=40:
                if only:need=(immediate<=3 or r.heat>=4 or bad)
                elif both:need=(immediate<=nextplate+4 or y==3 or bad)
                elif mode in (3,6):need=(immediate<=nextplate and (not peer_serves or r.heat>=4))
                if y==1 and peer_serves and not bad and r.heat<7 and not both:need=False
        if need:
            for c in bowls:add(c,0,lambda w:min(max(d[g][w],pots[g]+1) for g in busy)*.36)
        else:
            for c in supply:add(c,0,lambda w:.45*min(d[g][w]for g in (openpots or busy)))
    elif x==3 and y==5 and r.hand<18 and r.heat<5:
        target=min(busy,key=lambda g:pots[g]+.3*d[g][s])
        if d[target][s]>3:add(target,0)
        else:return 4
    else:
        for c in k.counters:
            if c not in stock:add(c,0,lambda w:.75*min(d[g][w]for g in (bowls if x==3 else supply)))
    if not cache:return None
    cost,eta,path,g=min(cache)
    nxt=k.moves[s][path[0]]//4
    hard=nxt==block or r.reps>=1 or r.carry>14
    if hard:
        alt=track(k,s,block,g)
        if alt:
            dur,other,w=min(alt)
            if dur<=eta+6 or r.reps or nxt==block or r.static>=3:
                path=other
        if k.moves[s][path[0]]//4==block:
            if r.reps or r.static>1 or y in (5,9):
                options=[(k.moves[s][b]//4,b)for b in range(4)if k.moves[s][b]//4 not in (s//4,block)]
                if not options:return 4
                def rank(a):return -sum(t//4!=a[0]for t in k.moves[a[0]*4][:4]),a[1]
                return min(options,key=rank)[1]
            return 4
    if path[0]==5 and x==5 and pots.get(g,0)>0:return 4
    if hard or k.ring:
        u=s
        for move in path[:min(len(path)-1,10 if k.ring else 4)]:
            r.stack.append((u,x,move));u=k.moves[u][move]
        if r.stack:
            r.stack.reverse()
            return r.stack.pop()[2]
    return path[0]

