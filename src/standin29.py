"""Recover from an immobile teammate by scheduling reachable work around their square.
Every decision uses the current observation, its geometry, and this episode's previous actions.
"""
from functools import lru_cache
from dynamics import encode
from track25 import Track
from option25 import paths,after
from rescue27 import direct,prompt,send,leave
from coral27 import family

@lru_cache(14000)
def take(k,s,block,kind,station):
    best=None
    for c in kind:
        r=paths(k,s,block).get(c)
        if r is None:continue
        q=paths(k,r.end,block).get(station)
        if q is None:continue
        p=(r.d+q.d,q.end,r.first)
        if best is None or p<best:best=p
    return best

@lru_cache(16000)
def finish(k,s,block):
    r=paths(k,s,block)
    return min(((r[c].d,r[c].end,r[c].first)for c in k.goals if c in r),default=None)

@lru_cache(32000)
def dispatch(k,s,block,ts,count):
    # Compare two-order and one-order travel. Empty hands at event boundaries.
    if not count:return 0,0,4
    best=(1999,1999,4)
    for j,p in enumerate(k.pots):
        add=ts[j]>20
        path=take(k,s,block,k.onions if add else k.plates,p)
        if path is None:continue
        d,end,a=path
        if not add:d=max(d,ts[j]+1)
        y=after(ts,j,d)
        if add:
            total,first,_=dispatch(k,end,block,y,count)
            value=(total+d,first+d,a)
        else:
            q=finish(k,end,block)
            if q is None:continue
            dt,pos,_=q
            z=tuple(t if t>20 else max(0,t-dt)for t in y)
            total,_,_=dispatch(k,pos,block,z,count-1)
            value=(d+dt+total,d+dt,a)
        best=min(best,value)
    return best

def solo(k,z,i,block,t):
    s=z[i];h=z[2+i];ts=z[4];stock=z[5]
    if h==1 and not any(w in (5,9)and c in paths(k,s,block) for c,w in stock):
        best=dispatch(k,s,block,ts,1)
        if best[0]<999:
            if best[0]+26<400-t:
                nxt=dispatch(k,s,block,ts,2)
                if nxt[0]<=400-t and nxt[1]<=best[1]+14:return nxt[0],nxt[2]
            return best[0],best[2]
    return direct(k,s,h,ts,stock,block)

def relay(e,move):
    a=send(e,int(move))
    for label in ('aid27','turns27','order29','player29','pantry27','coral27'):
        w=getattr(e,label,None)
        if w is None:continue
        if hasattr(w,'w'):w.w.last=a
        else:w.last=a
        if hasattr(w,'actor'):w.actor.pick=-1
    if hasattr(e,'journey29'):
        x=e.journey29;x.last=a;x.w.last=a;x.actor.pick=-1
    if hasattr(e,'forecast26')and hasattr(e.forecast26,'probe'):e.forecast26.probe.pick=-1
    return a

class Watch:
    def __init__(self):
        self.last=None;self.w=Track()
        self.since=-1
        self.actions=0
        self.repeats=0
        self.planned=0
    def move(self,k,z,i,t,proposal,mode):
        w=self.w
        actor=z[1-i]//4
        if self.last!=actor:
            self.since=-1;self.last=actor;self.planned=0
        h=z[3-i]
        if self.since<0:
            delay=(18,15,22,11,26,17,14,27,31,15)[mode]
            if w.still<delay:return
            if min(z[4])<=20 and h==5 and w.still<28:return
            if w.strong(9) and w.still<39:return
            if mode in (0,1,2,3,6,7,8) and w.dry<delay+4 and w.blocked<7:return
            if mode==5 and w.dry<14 and w.blocked<4 and w.still<42:return
            self.since=t;self.actions+=1
        if mode in (0,1,8):
            dt,a=direct(k,z[i],z[2+i],z[4],z[5],actor)
        else:
            dt,a=solo(k,z,i,actor,t)
        if dt<999:
            self.planned+=1
            return a
        lag=t-self.since
        if mode in (0,2):return
        if mode in (3,8)and lag%18>6:return
        return prompt(k,z,i,1+self.actions+lag//23,lag%23)

def apply(e,o,old,opts):
    k=e.k;m=e.surface24
    if k.bridge:return old(e,o)
    group=m if m is not None else 10+family(k)
    if group not in opts:return old(e,o)
    if not hasattr(e,'standin29'):e.standin29=Watch()
    x=e.standin29;t=o['step'];i=e.role;z=encode(k,o)
    x.w.observe(k,z,i,t)
    a=int(old(e,o))
    if not e.active and t>=10:
        u=x.move(k,z,i,t,a,opts[group])
        if u is not None and u!=a:a=relay(e,u)
    x.w.last=a
    return a
