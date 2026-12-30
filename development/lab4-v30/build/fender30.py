"""Avoid entering a one-exit aisle ahead of a cook carrying the same ingredient.
Use a short direct recovery if waiting for the partner cannot complete the order.
"""
from functools import lru_cache
from option25 import paths,FAR
from rescue27 import direct
from dynamics import encode

@lru_cache(96)
def aisles(k):
    d=(-k.w,k.w,1,-1)
    adj={q:tuple(q+a for a in d if q+a in k.floor) for q in k.floor}
    entrances={}
    for end,near in adj.items():
        if len(near)!=1:continue
        lane=[end];q=near[0]
        while len(adj[q])==2:
            prev=lane[-1];lane.append(q)
            q=next(x for x in adj[q]if x!=prev)
        if len(adj[q])>=3:entrances[q,lane[-1]]=tuple(lane)
    return entrances

class Recovery:
    def __init__(self,k):
        self.lanes=aisles(k)
        self.passed=-100
        self.near=[]
        self.defer=None
        self.until=-1
    def safe(self,a,k,actor,z,i,t,mode):
        s,q=z[i],z[1-i];h,g=z[i+2],z[3-i]
        x,y=s//4,q//4
        ts=z[4]
        self.near.append(y)
        if len(self.near)>32:self.near.pop(0)
        # At the junction let an approaching cook claim the dead end.
        if self.defer is not None:
            c=self.defer
            if t<=self.until and h==3 and ts[k.pots.index(c)]>20:
                target=paths(k,s,y).get(c,FAR)
                if target.d<90:return target.first
            self.defer=None
        if a<4 and h==g==3 and x!=y:
            lane=self.lanes.get((x,k.moves[s][a]//4))
            if lane and y not in lane and t-self.passed>=12:
                motion=k.moves[q][q%4]//4
                adjacent=any(v//4==x for v in k.moves[q][:4])
                if adjacent or any(v//4==x for v in k.moves[4*motion][:4]):
                    routes=paths(k,s,y);free=paths(k,s)
                    options=[]
                    for c,state in zip(k.pots,ts):
                        if state<=20:continue
                        p=routes.get(c,FAR)
                        if p.d>=90 or p.first==a or p.end//4 in lane:continue
                        options.append((p.d+(state-21)*2,c,p.first))
                    if options:
                        d,c,f=min(options)
                        self.passed=t;self.defer=c;self.until=t+min(15,d+2)
                        return f
        if mode<=1 or actor.dry<31 or t<52:return a
        # A partner can stall over a pair of cells without ever being still
        # for long enough to be classified as a stationary obstacle.
        quiet=actor.quiet[1]
        if quiet<29 or len(set(self.near))>5:return a
        if g==5 and max(ts)<=20 and min(ts)==0 or g==9 or actor.dry>=55:
            d,u=direct(k,s,h,ts,z[5],y)
            if d<999:return u
            d,u=direct(k,s,h,ts,z[5],0)
            if d<999 and (u==5 or k.moves[s][u]//4!=y or (actor.dry//9)%3):
                return u
        return a

def protect(e,o,action,mode):
    if e.active or not mode:return action
    trip=getattr(e,'journey29',None)
    if trip is None or trip.at<0 or not hasattr(trip.actor,'dry'):return action
    if not hasattr(e,'reserve30'):e.reserve30=Recovery(e.k)
    u=e.reserve30.safe(action,e.k,trip.actor,encode(e.k,o),e.role,int(o['step']),mode)
    if u!=action:
        trip.actor.option=-1
        trip.last=trip.w.last=u
        if hasattr(e,'standin29'):e.standin29.w.last=u
        if hasattr(e,'festival30'):e.festival30.w.last=u
    return u

