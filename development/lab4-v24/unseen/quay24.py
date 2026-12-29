"""Inventory-flow search for connected kitchens with a useful counter shortcut."""
from functools import lru_cache
from work13 import area,enact
from dynamics import step,encode
from cross import predict,transfer
import tide24
from tide24 import layout,expand
MODE=0

@lru_cache(64)
def eligible(k):
    return area(k) in (2,3) and bool(transfer(k))

@lru_cache(65536)
def potential(k,z,mode):
    s,q,h,v,ts,it=z
    d=k.dist
    pots=[(p,t)for p,t in zip(k.pots,ts)if t>20]
    loaded=[(p,t)for p,t in zip(k.pots,ts)if t<=20]
    geo=layout(k)
    total=0.
    for p,t in pots:
        total+=.19*(23-t)
    for p,t in loaded:
        total+=.60-.005*t+max(0.,.17-.01*geo.service[p])
    for x,w in ((s,h),(q,v)):
        if w==9:total+=.96-.013*min(d[g][x]for g in k.goals)
        elif w==3:
            dest=min((d[p][x]for p,t in pots),default=9)
            total+=max(.02,.163-.012*dest)
        elif w==5:
            dest=min((max(d[p][x],t+1)for p,t in loaded),default=18)
            total+=max(.0,.134-.009*dest)
        else:
            dt=min(d[o][x] for o in k.onions)
            if loaded:dt=min(dt,min(d[o][x]for o in k.plates))
            total+=max(0.,.064-.008*dt)
    for c,w in it:
        if w==9:total+=.74
        elif w==3:
            dist=min((k.link[c,p]for p,t in pots),default=7)
            reach=min(d[c][s],d[c][q])
            total+=max(.0,.128-.009*(dist+.5*reach))
        elif w==5:total+=.025
    return total

@lru_cache(24576)
def options(k,i,z,sty,extra):
    out=list(expand(k,i,z,sty,1))
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if extra and h in (1,3) and v in (1,3,5) and (h==3 or it) and min(ts)<=21:
        # A one-tick shift changes which cook reaches the serving face first.
        b=predict(k,z,1-i,sty)
        new,r=step(k,z,*((b,4)if i else(4,b)))
        if new!=z:
            known={v[0]for v in out}
            for end,n,moves,delay in expand(k,i,new,sty,1):
                if end not in known:out.append((end,n+r,(4,)+moves,delay))
    return tuple(out)

PROFILES=[
    (95,9,0,.002),
    (121,11,0,.0025),
    (122,11,1,.002),
    (165,9,0,.002),
    (104,14,1,.003),
    (94,11,1,.0015)
]
@lru_cache(2048)
def search(k,i,z,sty,h,mode):
    cap,width,extra,pref=PROFILES[mode]
    left=min(h,cap)
    estimate=potential if mode not in(4,5)else lambda k,z,m:tide24.merit(z)
    rate=1./layout(k).mean
    slots=[{}for _ in range(left+1)]
    slots[0][z]=0.,0,(),0.
    seen={}
    best=-1000;answer=();record=(0,-1000)
    for index,bucket in enumerate(slots):
        if not bucket:continue
        for state,(_,earned,plan,bonus) in sorted(bucket.items(),key=lambda row:-row[1][0])[:width]:
            prev=estimate(k,state,mode)
            if seen.get((state,earned),999)<=len(plan):continue
            seen[state,earned]=len(plan)
            for end,n,seq,delay in options(k,i,state,sty,extra):
                t=len(plan)+len(seq)
                total=n+earned
                if seen.get((end,total),999)<=t:continue
                if n and t<=h and (total,-t)>record:
                    record=total,-t
                    if left==h:answer=plan+seq
                val=estimate(k,end,mode)
                adv=bonus+pref*(left-t)*(n+val-prev)-.005*delay
                score=total+val+adv-rate*t
                if t>=left:
                    if left==h and record[0]:continue
                    if score>best:best=score;answer=plan+seq
                    continue
                pool=slots[max(index+1,t//5)]
                if end not in pool or score>pool[end][0]:
                    pool[end]=score,total,plan+seq,adv
        slots[index]=None
    return answer

class History(tide24.Forecast):
    def __init__(self):
        super().__init__()
        self.a=4
    def plan(self,k,z,i,h):
        self.last=self.a
        self.action=self.a
        self.watch(k,z,i)
        if not self.active or self.n<12 or self.revisit[z]>=3:
            self.route.clear();return
        if self.route and self.route[-1][0]!=z:self.route.clear()
        if not self.route:
            seq=search(k,i,z,self.style,min(h,PROFILES[MODE][0]+1),MODE)
            if not seq:return
            v=z
            for a in seq[:24]:
                self.route.append((v,a))
                b=predict(k,v,1-i,self.style)
                v,_=step(k,v,*((b,a)if i else(a,b)))
            self.route.reverse()
        return self.route.pop()[1]

def attempt(k,z,i,r,h):
    if eligible(k):return r.plan(k,z,i,h)

def choose(e,obs,old):
    if not eligible(e.k):return old(e,obs)
    if not hasattr(e,'quay24'):e.quay24=History()
    r=e.quay24
    a=r.plan(e.k,encode(e.k,obs),e.role,obs['remaining'])
    if a is None:r.a=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
