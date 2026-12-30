"""Avoid entering the last free cell before a station if a second cook is arriving."""
from functools import lru_cache
from dynamics import encode
from option25 import paths,FAR
@lru_cache(48)
def corridor(k):
    adj={s:tuple(u for u in (s-k.w,s+k.w,s+1,s-1)if u in k.floor)for s in k.floor}
    enter={};exits={}
    for tip,neighbours in adj.items():
        if len(neighbours)!=1:continue
        lane=[tip];j=neighbours[0]
        while len(adj[j])==2:
            p=lane[-1];lane.append(j)
            j=next(v for v in adj[j]if v!=p)
        if len(adj[j])<3:continue
        points=tuple(c for c in k.onions+k.pots+k.plates+k.goals if any(k.dist[c].get(4*x+d,90)==1 for x in lane for d in range(4)))
        if points:
            enter[j,lane[-1]]=(tuple(lane),points)
            exits[j]=adj[j]
    return enter,exits

class Reservation:
    def __init__(self,k,mode):
        self.lanes,self.exits=corridor(k)
        self.mode=mode;self.cool=-50;self.last=-1;self.turn=-1
    def choose(self,k,z,i,t,u):
        if not self.lanes or u>=4 or t<10 or self.cool>t:return u
        s,q=z[i],z[1-i]
        x,y=s//4,q//4
        next0=k.moves[s][u]//4
        lane=self.lanes.get((x,next0))
        if not lane:return u
        cells,points=lane
        if y in cells:return u
        h,v=z[i+2],z[3-i];pots=z[4]
        need=max(pots)>20;ready=min(pots)<=20
        matching=None
        for c in points:
            if c in k.onions and h==v==1 and need and len(k.onions)==1:matching=c;break
            if c in k.plates and h==v==1 and ready:matching=c;break
            if self.mode>=1 and c in k.pots:
                wait=pots[k.pots.index(c)]
                if (h==v==3 and wait>20)or(h in (1,3)and v==5 and wait<=21)or(h==v==5 and wait<=20):
                    matching=c;break
            if self.mode>=2 and c in k.goals and h==v==9:matching=c;break
        if matching is None:return u
        normal=paths(k,q).get(matching,FAR)
        blocked=paths(k,q,x).get(matching,FAR)
        if normal.d>=90 or blocked.d<=normal.d+1:return u
        delta=normal.d-paths(k,s).get(matching,FAR).d
        facing=k.moves[q][q%4]//4
        if delta>min(4,len(cells)+1)or delta<=0:return u
        if self.mode<2 and delta>1 and normal.first!=q%4:return u
        # Leave for a branch from which another assignment remains reachable.
        # Never pick a stationary bump or block the observed approach.
        options=[]
        for a,p in enumerate(k.moves[s][:4]):
            c=p//4
            if c==x or c==y or c==facing or c==next0 or c in cells:continue
            ways=sum(b//4!=c for b in k.moves[p][:4])
            if ways<2:continue
            goal=0
            if h==3:
                goal=min((paths(k,p).get(b,FAR).d for b,n in zip(k.pots,pots)if n>20 and b!=matching),default=0)
            if h==1 and ready and matching in k.onions:
                goal=min(paths(k,p).get(b,FAR).d for b in k.plates)
            d=abs(c//k.w-y//k.w)+abs(c%k.w-y%k.w)
            if d<=1:continue
            options.append((goal-ways-.24*d,a))
        if not options:return u
        self.cool=t+min(14,6+len(cells));self.turn=t
        return min(options)[1]
def protect(e,o,action,mode):
    if mode<0 or e.active or e.surface24 is not None:return action
    trip=getattr(e,'journey29',None)
    if trip is None or trip.at<0 or not hasattr(trip.actor,'option'):return action
    t=int(o['step'])
    if t>362:return action
    if not hasattr(e,'lanes30'):e.lanes30=Reservation(e.k,mode)
    r=e.lanes30
    u=r.choose(e.k,encode(e.k,o),e.role,t,action)
    if u!=action:
        trip.actor.option=-1;trip.last=trip.w.last=u
        if hasattr(e,'standin29'):e.standin29.w.last=u
        if hasattr(e,'festival30'):e.festival30.w.last=u
    return u

