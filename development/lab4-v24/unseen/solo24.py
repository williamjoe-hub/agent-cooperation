"""Nearly passive partner. Compare future onion, plate and soup trips in continuous time."""
from functools import lru_cache
from dynamics import encode,step
from robust import journeys
from work13 import area,enact
from cross import predict

MODE=0

def after(t,d):
    return t if t>20 else max(0,t-d)

def load(ts,j,elapsed):
    v=19 if ts[j]==21 else ts[j]-1
    return (after(ts[0],elapsed),v) if j else (v,after(ts[1],elapsed))

def serve(ts,j,elapsed):
    return (after(ts[0],elapsed),23) if j else (23,after(ts[1],elapsed))

@lru_cache(8192)
def trips(k,s,h,sites,p):
    # Shortest walks through one specified class of supply to each useful pot face.
    options={}
    if h==1:
        starts=[(f,len(m),c)for c in sites for f,m in journeys(k,s,-1)[c]]
    else:
        starts=[(s,0,p)]
    for f,n,c in starts:
        for g,u in journeys(k,f,-1)[p]:
            t=n+len(u)
            if g not in options or t<options[g][0]:
                options[g]=(t,c)
    return tuple((g,t,c)for g,(t,c) in options.items())

@lru_cache(8192)
def sold(k,s):
    return min((len(m),f) for g in k.goals for f,m in journeys(k,s,-1)[g])

@lru_cache(48000)
def finish(k,s,ts,n):
    if n<=0:return 0
    best=1000
    for j,p in enumerate(k.pots):
        if ts[j]>20:
            for f,t,_ in trips(k,s,1,k.onions,p):
                best=min(best,t+finish(k,f,load(ts,j,t),n))
        else:
            for mid,t,_ in trips(k,s,1,k.plates,p):
                onward,f=sold(k,mid)
                total=max(t,ts[j]+1)+onward
                best=min(best,total+finish(k,f,serve(ts,j,total),n-1))
    return best

def proposals(k,s,h,ts,it,n):
    # A stocked onion or plate is allowed on the very first leg.
    for j,p in enumerate(k.pots):
        if ts[j]>20:
            if h not in (1,3):continue
            onions=k.onions+tuple(c for c,v in it if v==3)
            for f,t,c in trips(k,s,h,onions,p):
                nextval=load(ts,j,t)
                future=finish(k,f,nextval,n)
                yield t+future,t,c,3,j,f
        else:
            if h not in (1,5):continue
            plates=k.plates+tuple(c for c,v in it if v==5)
            for mid,t,c in trips(k,s,h,plates,p):
                onward,f=sold(k,mid)
                total=max(t,ts[j]+1)+onward
                future=finish(k,f,serve(ts,j,total),n-1)
                yield total+future,total,c,5,j,mid

class History:
    def __init__(self):
        self.prev=None;self.a=4;self.n=0
        self.err=[0,0,0]
        self.waste=self.flat=self.stuck=self.held=self.own=self.static=self.clash=0
        self.jobs=[0,0,0]
        self.targets=[]
        self.load=self.plate=self.place=0
        self.active=0
        self.path=[]
        self.goal=None
        self.known=False
        self.off=False
    def see(self,k,z,i):
        o=self.prev;self.prev=z
        if o is None:return
        j=1-i
        self.n+=1
        self.active=max(self.active-1,0)
        self.flat=self.flat+1 if z[4]==o[4]else 0
        self.waste=self.waste+1 if min(z[4])==0 else 0
        self.stuck=self.stuck+1 if o[i]//4==z[i]//4 else 0
        self.static=self.static+1 if o[j]//4==z[j]//4 else 0
        self.held=self.held+1 if o[j+2]==z[j+2] else 0
        self.own=self.own+1 if o[i+2]==z[i+2] else 0
        self.clash=self.clash+1 if k.moves[o[i]][self.a]//4!=z[i]//4 else 0
        v,u=o[j+2],z[j+2]
        if v!=u:
            if v==3 and u==1 and any(a>20 and a>b for a,b in zip(o[4],z[4])):
                self.jobs[0]+=1
                self.load=self.n
            elif v==5 and u==9:
                self.jobs[1]+=1
                self.plate=self.n
            elif v==9 and u==1 and not any(w==9 for c,w in z[5]):
                self.jobs[2]+=1
                self.place=self.n
        if not self.own:self.goal=None
        for m in range(3):
            a=predict(k,o,j,m)
            v,_=step(k,o,*((a,self.a)if i else(self.a,a)))
            self.err[m]+=int(v!=z)
        self.known=self.n>=12 and min(self.err)<.13*self.n
        if self.known:self.active=0

def leg(k,s,h,q,v,ts,it,r,remaining):
    if h==9:return k.goals[0]
    if h==1:
        ready=[c for c,w in it if w==9]
        if ready:return min(ready,key=lambda c:k.dist[c][s])
    # Independently reserve a plate trip or a load that the other agent is already carrying.
    live=(r.held<18 and r.static<7)
    loadable=[j for j,t in enumerate(ts)if t>20]
    cooking=[j for j,t in enumerate(ts)if t<=20]
    one=remaining<=60
    n=1 if one else (2 if remaining<125 else 3)
    reserve=-1
    if v==5 and cooking and live:
        reserve=min(cooking,key=lambda j:max(ts[j]+1,k.dist[k.pots[j]][q])+.25*ts[j])
    if v==3 and loadable and live and h==1:
        j=min(loadable,key=lambda j:k.dist[k.pots[j]][q]+2*(ts[j]-21))
        t=k.dist[k.pots[j]][q]
        if t<=9:
            ts=load(ts,j,0)
            if ts[j]==19:ts=(ts[0],20)if j else(20,ts[1])

    rows=[]
    for cost,t,c,w,j,f in proposals(k,s,h,ts,it,n):
        if c in k.pots:
            if h==3 and ts[j]<=20 or h==5 and ts[j]>20:continue
        priority=0
        if w==5:
            if reserve==j and not one:priority+=15
            if r.waste>=8 and v!=5:priority-=min(14,r.waste*.6)
        if h==1 and w==3 and v==3 and live:priority+=2
        if c==r.goal:priority-=3.5
        if h==3 and k.dist[c][s]==1:priority-=3
        rows.append((cost+priority,t,c))
    if rows:return min(rows)[-1]
    if h in (3,5):
        other=k.plates if h==3 else k.onions
        valid=(c for c in k.counters if c not in dict(it))
        return min(valid,key=lambda c:k.dist[c][s]+min(k.link[c,v]for v in other),default=None)

def attempt(k,z,i,r,left):
    r.see(k,z,i)
    if r.n<16 or r.known or left<=10:return
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    err=min(r.err)/r.n
    if not r.active:
        if err<.187:return
        weak=(r.n>=50 and r.jobs[0]+r.jobs[1]+r.jobs[2]<.031*r.n)
        urgent=(r.waste>=11 and v!=5 or r.waste>=17 and r.held>=14)
        paused=r.flat>=14 and (r.held>=13 or r.own>=12)
        if MODE in (0,1) and (urgent or paused or weak):r.active=58
        if MODE==2 and (urgent or paused):r.active=40
        if MODE==3 and (err>.31 or weak or urgent or paused):r.active=80
        if MODE==4 and (err>.187 or paused):r.active=110
        if MODE==5 and weak:r.active=100
    if not r.active:return
    c=leg(k,s,h,q,v,ts,it,r,left)
    if c is None:return
    r.goal=c
    a=k.first[c][s]
    if a==5:
        if h==5 and c in k.pots and ts[k.pots.index(c)]>0:return 4
        return a
    if r.clash or r.static>=3 or k.moves[s][a]//4==q//4:
        paths=journeys(k,s,q//4).get(c)
        if paths:
            m=min(paths,key=lambda v:len(v[1]))[1]
            if len(m)<=k.dist[c][s]+3 or r.clash>=2 or r.stuck>=4:return m[0]
        if r.clash>=2 or r.stuck>=4:
            r.active=0
            r.goal=None
            return
    return a

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'solo24'):e.solo24=History()
    r=e.solo24
    z=encode(e.k,obs)
    a=attempt(e.k,z,e.role,r,obs['remaining'])
    if a is None:r.a=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
