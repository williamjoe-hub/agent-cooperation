"""Local minimum-cost job assignment with a timed intervention after stalled cooking."""
from functools import lru_cache
from dynamics import encode
from robust import journeys
from work13 import area,enact
MODE=12

@lru_cache(128)
def geo(k):
    sides={}
    for c in k.counters+k.pots+k.onions+k.goals+k.plates:
        sides[c]=[s for s,d in k.dist[c].items() if d==1]
    svc={p:min(k.link[p,g] for g in k.goals)for p in k.pots}
    load={p:min(k.link[p,o]+k.link[o,p]for o in k.onions)for p in k.pots}
    return sides,svc,load

class Watch:
    def __init__(self):
        self.prev=None
        self.steps=self.flat=self.waste=self.here=self.their=self.hand=self.since=self.dry=self.agree=0
        self.stuck=self.err=self.active=0
        self.slots={}
        self.last=self.pick=self.tmp=None
        self.asked=0
        self.x=0
    def observe(self,k,z,i):
        o=self.prev
        self.prev=z
        if o is None:return
        self.steps+=1
        self.active=max(0,self.active-1)
        self.flat=self.flat+1 if o[4]==z[4] else 0
        delivered=any(o[p]==9 and z[p]==1 for p in (2,3)) and o[5]==z[5]
        self.dry=0 if delivered else self.dry+1
        if delivered:self.active=0
        self.here=self.here+1 if o[i]//4==z[i]//4 else 0
        self.their=self.their+1 if o[1-i]//4==z[1-i]//4 else 0
        self.hand=self.hand+1 if o[i+2]==z[i+2] else 0
        self.since=self.since+1 if o[3-i]==z[3-i] else 0
        if o[i+2]!=z[i+2] or o[4]!=z[4]:
            self.slots.clear()
            self.pick=None
        key=(z[i]//4,z[1-i]//4)
        self.stuck=self.slots[key]=1+self.slots.get(key,0)
        self.waste=self.waste+1 if min(z[4])==0 else 0
        if self.last is not None and k.moves[o[i]][self.last]//4!=z[i]//4:self.err+=1
        else:self.err=0

def task(k,z,i,r,mode):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    blocked=q//4
    d=k.dist
    sides,svc,load=geo(k)
    paths=journeys(k,s,-1)
    free=journeys(k,s,blocked)
    stock=dict(it)
    rows=[]
    def add(c,extra,wait=0,bonus=0):
        if c not in paths:return
        blockedpen=min(8,1+r.err+r.their*.24)
        for f,path in paths[c]:
            length=len(path)
            prop=max(wait+1,length)
            if extra is None:cost=0
            else:cost=extra(f,length)
            score=prop+cost+bonus
            if r.pick==c:score-=1.5
            rows.append((score+(blockedpen if not c in free else 0),c,f))
    loaded=[(p,t) for p,t in zip(k.pots,ts) if t<=20]
    empty=[(p,t) for p,t in zip(k.pots,ts) if t>20]
    urgent=[(p,t)for p,t in loaded if v!=5 or len(loaded)>1 or r.since>=14 or d[p][q]>d[p][s]+6]
    if h==9:
        for c in k.goals:add(c,None)
    elif h==3 and empty:
        for p,t in empty:
            duplicate=v==3 and t==21 and d[p][q]<d[p][s] and len(empty)>1
            add(p,None,bonus=(t-21)*2.6+load[p]*.38+svc[p]*.22+6*duplicate)
    elif h==5 and loaded:
        for p,t in loaded:
            if v==5 and len(loaded)>1 and d[p][q]<d[p][s] and d[p][q]==min(d[po][q]for po,_ in loaded):pen=8
            else:pen=0
            add(p,lambda f,n:min(d[g][f]for g in k.goals)*.75,t,pen)
    elif h!=1:
        for c in k.counters:
            if c in stock:continue
            nxt=k.plates if h==3 else k.onions
            add(c,lambda f,n:min(d[x][f] for x in nxt))
    else:
        for c,w in it:
            if w==9:add(c,lambda f,n:min(d[g][f]for g in k.goals),bonus=-36)
        if loaded:
            for c in k.plates+tuple(c for c,x in it if x==5):
                def close(f,n):
                    return min(max(d[p][f],t+1-n)+.35*svc[p]+(12 if v==5 and len(loaded)==1 and r.since<13 else 0) for p,t in loaded)
                add(c,close,bonus=-4.-min(20,r.waste)*.28)
        if empty:
            for c in k.onions+tuple(c for c,x in it if x==3):
                def fill(f,n):
                    return min(d[p][f]+1.5*(t-21)+.15*load[p] for p,t in empty)
                add(c,fill)
    if not rows:return None
    _,c,f=min(rows)
    r.pick=c
    path=next(path for x,path in paths[c]if x==f)
    if h==5 and c in k.pots and s==f and ts[k.pots.index(c)]>0:return 4
    if c in free:
        fav=min((len(m)+(x!=f)*2,x,m) for x,m in free[c])
        if len(fav[2])<=len(path)+4 or r.err>=2 or r.stuck>=3:
            path=fav[2]
    if r.tmp:
        b=r.tmp.pop(0)
        if k.moves[s][b]//4!=blocked:return b
        r.tmp=None
    if r.err>=2 or r.stuck>=4 and r.stuck%3!=1:
        a=path[0]
        if r.err==2 and r.stuck<4:return 4
        if r.stuck>=4 or r.err>=3:
            opt=[]
            for a,n in enumerate(k.moves[s][:4]):
                if n//4 in (s//4,blocked):continue
                degree=sum(v//4!=n//4 for v in k.moves[n][:4])
                penalty=r.slots.get((n//4,blocked),0)+d[c][n]*.3-degree
                opt.append((penalty,a))
            if opt:
                r.tmp=[4,4]
                return min(opt)[-1]
    return path[0]

def choose(e,obs,old):
    k,i=e.k,e.role
    if area(k) not in (2,3,1):return old(e,obs)
    if not hasattr(e,'terrain22'):e.terrain22=Watch()
    r=e.terrain22
    z=encode(k,obs)
    r.observe(k,z,i)
    mode=MODE
    if r.active<=0 and obs['remaining']>12:
        trigger=(r.flat>=24 or (r.here>=9 and r.flat>=12) or r.stuck>=7 or r.waste>=33 or r.hand>=30)
        if mode==2:trigger=r.flat>=18 or r.here>=8 and r.flat>=10 or r.stuck>=5 or r.waste>=24 or r.hand>=22
        elif mode==3:trigger=r.flat>=14 or r.stuck>=4 or r.waste>=18 or r.hand>=18
        elif mode==4:trigger=r.flat>=28 or r.stuck>=8 or r.waste>=55 or r.hand>=37
        elif mode==12:
            trigger=(area(k)==3 and r.flat>=21 and (r.stuck>=12 or r.here>=11 or (r.hand>=42 and r.flat>=42))) or (area(k)==2 and r.flat>=40 and r.stuck>=10)
        elif mode>=13:
            h,v,ts=z[2+i],z[3-i],z[4]
            wrong=h==3 and max(ts)==0 and r.flat>=9
            early=min(ts)>20 and v==5 and (h==5 or (h==1 and r.flat>=13 and r.hand>=6))
            extra=h==5 and min(ts)>20 and r.hand>=16 and v!=3
            trigger=wrong or early or extra
            if mode==14: trigger=wrong or early
            if mode==15: trigger=wrong
            if mode==16: trigger=wrong or early or extra or (r.flat>=34 and r.stuck>=6 and r.their<12)
        if trigger:
            r.active=80
            r.pick=None
            r.tmp=None
    if r.active>0:
        u=task(k,z,i,r,mode)
        if u is not None:
            r.x+=1
            r.last=u
            return enact(e,u)
    r.last=old(e,obs)
    return r.last

