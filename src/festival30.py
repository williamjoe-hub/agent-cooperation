"""Longer joint event search for a cooperative partner with predictable routes."""
from functools import lru_cache
from operator import itemgetter
from dynamics import encode,step
from track25 import Track
from cross import predict
from express25 import available,leg,clipped
from option25 import paths

_FOOD=(.546,)*21+(.361,.18,0.)
_CLOCK=tuple(.136-.0068*i for i in range(21))+(0.,0.,0.)

@lru_cache(16000)
def _floor(k,pose,p):
    a=paths(k,pose)
    o=k.onions[0];b=k.plates[0];x=k.goals[0]
    return a[p].d,a[b].d+paths(k,a[b].end)[p].d,a[o].d+paths(k,a[o].end)[p].d,a[x].d

@lru_cache(50000)
def estimate(k,z,kind):
    s,q,h,v,ts,items=z
    y=_FOOD[ts[0]]+_FOOD[ts[1]]+_CLOCK[ts[0]]+_CLOCK[ts[1]]
    if not kind:
        hand={1:0.,3:.08,5:.052,9:.84}
        return y+hand[h]+hand[v]+.02*min(3,len(items))
    r=0.;busy=0;need=0;ready=32
    for p,t in zip(k.pots,ts):
        u=_floor(k,s,p);b=_floor(k,q,p)
        if t>20:
            need+=t-20
            d=min(u[0]if h==3 else u[2],b[0]if v==3 else b[2])
            if t==21:r+=.018
            r+=.007*max(0,10-d)
        else:
            busy+=1
            d=min(u[0]if h==5 else u[1],b[0]if v==5 else b[1])
            ready=min(ready,d)
            r-=.009*min(14,max(d-t-1,0))
    if busy and 5 not in (h,v):r+=.006*max(0,8-ready)
    for pose,hand in ((s,h),(q,v)):
        if hand==3:r+=.077 if need else .054
        elif hand==5:r+=.067 if busy else .016
        elif hand==9:r+=.99-.018*min(20,_floor(k,pose,k.pots[0])[3])
    for c,a in items[:3]:r+=.038 if a==3 else .03 if a==5 else .685
    return y+r

@lru_cache(5000)
def _shelves(k,s,h):
    destinations=k.goals if h==9 else k.pots
    r=paths(k,s)
    lines=[]
    for c in sorted(k.counters):
        if c not in r:continue
        travel=r[c].d
        if travel>12:continue
        adjacent=tuple(x for x,d in k.dist[c].items()if d==1)
        if not adjacent:continue
        near=min(k.dist[p][x]for x in adjacent for p in destinations)
        gap=travel+near
        shared=len(adjacent)>1
        price=gap+.24*travel-2.35*shared+.15*abs(near-travel)
        lines.append((price,c,near,travel,shared))
    return tuple(sorted(lines)[:8])

@lru_cache(36000)
def options(k,s,q,h,v,ts,items,kind):
    work=list(available(k,s,h,v,ts,items,True))
    if not kind:return tuple(work)
    held=dict(items)
    if h==1:
        if k.plates[0]not in work and min(ts)<=22:work.append(k.plates[0])
        if k.onions[0]not in work and max(ts)>20:work.append(k.onions[0])
        for c,g in items:
            if c not in work and (g==9 or g==3 and max(ts)>20 or g==5 and min(ts)<=20):
                work.append(c)
    elif len(items)<3:
        if h==3 and v in (5,1) and 0<=min(ts)<12:
            for p,n in zip(k.pots,ts):
                if p not in work and n+1<=k.dist[p][s]+4:work.append(p)
        best=None
        for price,c,near,d,shared in _shelves(k,s,h):
            if c in held or c in work:continue
            mate=k.dist[c][q]
            if h==9:
                if v!=1 or min(k.dist[p][s]for p in k.goals)<5:continue
                if max(d,mate)+near>k.dist[k.goals[0]][s]+3:continue
            if not shared and h==3 and min(ts)>20 and v!=3:continue
            score=price+.46*mate
            if best is None or score<best[0]:best=score,c
        if best is not None:work.append(best[1])
    return tuple(dict.fromkeys(work))

@lru_cache(48000)
def branch(k,i,style,z,kind):
    a=z[i];q=z[1-i];h=z[i+2];v=z[3-i]
    out=[]
    for c in options(k,a,q,h,v,z[4],z[5],kind):
        y,score,seq,changes=leg(k,i,style,True,z,c)
        if y==z:continue
        out.append((y,score,seq,changes,estimate(k,y,kind)))
    return tuple(out)

@lru_cache(1900)
def search(k,i,style,z,remaining,mode):
    # Keep the time buckets narrow enough to retain longer routes near doors.
    cap,width,slot,kind,factor,cost,pref=mode
    h=min(remaining,cap)
    groups=[{}for _ in range(h+1)]
    groups[0][z]=(0.,z,0,0,0.,None,(),estimate(k,z,kind))
    seen=[{}for _ in range(2*h+3)]
    best=-1000;end=None
    worth=.082 if remaining<=h else factor
    for n,states in enumerate(groups):
        if not states:continue
        for rec in sorted(states.values(),key=itemgetter(0),reverse=True)[:width]:
            _,x,t,count,extra,_,_,v=rec
            for y,r,seq,delta,price in branch(k,i,style,x,kind):
                finish=t+len(seq)
                if finish>=h:
                    if finish>h:
                        r,price=clipped(x,delta,h-t)
                    score=count+r+extra+price*worth
                    if score>best:
                        best=score;end=rec,seq[:h-t]
                    continue
                m=count+r
                if seen[m].get(y,999)<=finish:continue
                seen[m][y]=finish
                bonus=extra+(h-finish)*pref*(r+price-v)
                rank=m+price+bonus-cost*finish
                pool=groups[max(n+1,finish//slot)]
                old=pool.get(y)
                if old is None or old[0]<rank:
                    pool[y]=(rank,y,finish,m,bonus,rec,seq,price)
        groups[n]=None
    if end is None:return ()
    rec,moves=end
    chain=[moves]
    while rec[5]is not None:
        chain.append(rec[6]);rec=rec[5]
    result=[]
    for seq in reversed(chain):
        for a in seq:
            result.append((z,a))
            if len(result)>=26:return tuple(result)
            b=predict(k,z,i^1,style)
            z,_=step(k,z,*((b,a) if i else(a,b)))
    return tuple(result)

PRESETS=((87,13,6,1,.87,.028,.003),(101,16,6,1,.94,.025,.0025),
         (106,20,5,0,.82,.029,.003),(72,11,6,1,.88,.032,.003))
class Match:
    def __init__(self):
        self.w=Track();self.plan=[];self.laststyle=-1
        self.engaged=False;self.off=False
    def move(self,e,o,old,variant):
        i=e.role;k=e.k;t=o['step']
        if self.off:return old(e,o)
        z=encode(k,o);w=self.w
        w.observe(k,z,i,t)
        if t>=27 and w.other(22) or self.engaged and (w.dry>60 or w.pause>=9):
            self.off=True
        if e.active or self.off or not(w.strong(10)or self.engaged and w.strong(8)):
            self.plan.clear()
            w.last=int(old(e,o))
            return w.last
        style=w.ll.index(max(w.ll))
        if self.plan and (self.plan[-1][0]!=z or style!=self.laststyle):self.plan.clear()
        self.laststyle=style
        self.engaged=True
        if not self.plan:
            plan=search(k,i,style,z,min(o['remaining'],PRESETS[variant][0]+1),PRESETS[variant])
            self.plan=list(reversed(plan))
        if self.plan:
            w.last=int(self.plan.pop()[1])
        else:w.last=int(old(e,o))
        return w.last

def act(e,o,old,modes):
    if e.surface24 is None and e.response.unseen and not e.k.bridge and len(e.k.pots)==2:
        from coral27 import family
        mode=modes.get(family(e.k))
        if mode is not None:
            if not hasattr(e,'festival30'):e.festival30=Match()
            return e.festival30.move(e,o,old,mode)
    return old(e,o)

