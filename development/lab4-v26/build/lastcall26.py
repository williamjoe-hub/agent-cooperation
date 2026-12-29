"""Plan the final service from the remaining clock, including plate acquisition and delivery."""
from functools import lru_cache
from robust import journeys
from dynamics import encode
INF=500
@lru_cache(10000)
def goal(k,s,b):
    paths=journeys(k,s,b)
    return min((path for c in k.goals for pose,path in paths.get(c,())),key=len,default=())
@lru_cache(5500)
def pairs(k,s,b,plates,pot):
    # Collect a plate, reach a usable face and serve. Store only Pareto-optimal time pairs.
    result=[]
    if plates is None:options=[(s,())]
    else:
        first=journeys(k,s,b)
        options=[path for c in plates for path in first.get(c,())]
    for end,seq in options:
        for pose,walk in journeys(k,end,0 if seq else b).get(pot,()):
            tail=goal(k,pose,0)
            if not tail:continue
            result.append((len(seq)+len(walk),len(tail),seq+walk,tail))
    best=INF;out=[]
    for p in sorted(result):
        if p[1]<best:best=p[1];out.append(p)
    return tuple(out)
def routes(k,z,i,b=0,release=True):
    s,h=z[i],z[2+i];timers=z[4];items=z[5];L={}
    if h==9:
        path=goal(k,s,b)
        if path:L[-(i+1)]=(len(path),0,path)
        return L
    stock=dict(items);pots=[(c,u)for c,u in zip(k.pots,timers)if u<=20]
    if not pots and 9 not in stock.values():return L
    plates=tuple(k.plates)+tuple(c for c,g in items if g==5)
    starts=[(s,())]
    if h==3:
        if not release:return L
        free=[c for c,u in zip(k.pots,timers)if u>20]+[c for c in k.counters if c not in stock]
        labels=journeys(k,s,b)
        starts=sorted((v for c in free for v in labels.get(c,())),key=lambda a:len(a[1]))[:5]
    for p,pre in starts:
        for c,u in pots:
            for grab,d,seq,tail in pairs(k,p,b if not pre else 0,plates if h!=5 else None,c):
                early=grab+len(pre)
                ready=max(early,u+1)
                dt=ready+d
                if c not in L or (dt,ready)<L[c][:2]:
                    L[c]=(dt,ready,pre+seq[:-1]+(4,)*(ready-early)+(5,)+tail)
        if h!=5:
            for c,g in items:
                if g!=9:continue
                for t,seq in journeys(k,p,b if not pre else 0).get(c,()):
                    tail=goal(k,t,0)
                    if not tail:continue
                    plan=pre+seq+tail
                    if c not in L or len(plan)<L[c][0]:
                        L[c]=(len(plan),len(pre)+len(seq),plan)
    return L
def opens(k,z,i,h):
    # A new pot can no longer pay for the cooking time, service, and last trip.
    if h<=22:return False
    for c,v in zip(k.pots,z[4]):
        if v<=20:continue
        for j in (i,1-i):
            for pose,seq in journeys(k,z[j],0).get(c,()):
                after=goal(k,pose,0)
                if not after:continue
                arrival=len(seq)+(0 if z[2+j]==3 else 2)
                if arrival+20+len(after)+max(0,v-21)*2<=h:return True
    return False
def guard(k,z,i,other):
    if not other:return
    s=z[i];q=z[1-i]
    route=min(other.values())[2]
    steps=[q//4]
    for a in route[:4]:
        q=k.moves[q][a]
        steps.append(q//4)
    if s//4 not in steps:return 4
    scores=[]
    for a,y in enumerate(k.moves[s][:4]):
        c=y//4
        if c==s//4 or c in steps[:2]:continue
        deg=sum(v//4!=c for v in k.moves[y][:4])
        scores.append((c in steps,-deg,a))
    return min(scores)[-1]if scores else 4
class Closing:
    def __init__(self):
        self.last=None;self.slow=0;self.side=0;self.live=False
        self.task=None;self.jam=0;self.move=4;self.wait=0
    def choose(self,k,z,i,h,v):
        s,q=z[i],z[1-i];g=z[i+2];b=z[3-i]
        old=self.last;self.last=z
        if old:
            self.slow=self.slow+1 if q==old[1-i]and b==old[3-i]else 0
            self.wait=self.wait+1 if q//4==old[1-i]//4 and b==old[3-i]else 0
            self.jam=self.jam+1 if k.moves[old[i]][self.move]//4!=s//4 else 0
        if not self.live and (h>v//10 or opens(k,z,i,h) and h>25):return
        mode=v%10
        narrow=v>=1000
        if narrow:
            cap=(v//1000-1)
            mode=v%10
            if not self.live and (h>29 or g==9 or (g==5 and mode==8)):return
        blocked=q//4 if self.jam or self.slow>=3 else 0
        ready=routes(k,z,i,blocked)
        if blocked and not ready:ready=routes(k,z,i)
        if not ready and not self.live:return
        other=routes(k,z,1-i)
        mate=[c for c,a in other.items()if a[0]<=h]
        theirs=min(mate,key=lambda c:other[c][:2],default=-8)
        feasible=[c for c,a in ready.items()if a[0]<=h]
        if not feasible and not self.live:return
        if narrow and not self.live:
            if b==5 and len(feasible)<=1 and self.wait<9 and (mate or self.slow<2):return
            if b==9 and mode==8:return
            if mode in (7,8,9) and (b==1 and mate and (not self.wait or self.wait<4)):
                if any(c in feasible and other[c][0]+2<=h for c in mate):return
            if mode in (2,3,6) and b==1 and mate and len(feasible)==1 and self.slow<4 and theirs==feasible[0]:return
            if mode in (1,2,6,7) and g==3 and k.w<=5:return
            if mode in (4,6) and g==5:return
        pocket=[]
        for c in feasible:
            t,d,seq=ready[c]
            penalty=0
            if c==theirs and b!=9:
                full,grab,_=other[c]
                trust=b==5 and (self.wait<6 or min(z[4])>0)
                if trust and g!=5 and (full<=t+3 or grab<=d+2):
                    if not self.live:continue
                    penalty+=20
                if mode in (1,3,5,7,9) and b==1 and g not in (5,9) and self.slow<3 and grab+2<=d and len(mate)<=1:
                    if not self.live:continue
                    penalty+=12
                if b==5 or b==1 and grab<=d:penalty+=14
            if self.task==c:penalty-=3
            pocket.append((penalty+t+(.08*d),c,seq))
        if not pocket:
            if not self.live:return
            self.task=None
            return guard(k,z,i,other)if other else 4
        _,c,seq=min(pocket)
        if narrow and not self.live and h-len(seq)>cap:return
        u=seq[0]
        if not self.live and g==3 and mode in (3,4) and h>17:return
        if not self.live and mode in (5,6) and g==9:return
        if u<4 and k.moves[s][u]//4==q//4:
            alt=routes(k,z,i,q//4)
            if c in alt and alt[c][0]<=h and (self.jam or alt[c][0]<=ready[c][0]+1):
                u=alt[c][2][0]
            elif not self.live and self.slow>=3:return
            elif self.live and self.jam>=2:
                u=guard(k,z,i,other)if other else 4
        self.live=True;self.task=c
        return u
def play(e,obs,prior,v=301):
    h=obs['remaining']
    if h>36 or e.active:return prior(e,obs)
    if not hasattr(e,'close26'):e.close26=Closing()
    r=e.close26
    a=r.choose(e.k,encode(e.k,obs),e.role,h,v)
    if a is None:a=prior(e,obs)
    r.move=a
    return int(a)
