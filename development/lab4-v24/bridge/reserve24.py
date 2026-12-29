"""Adaptive one-slot pacing when a cook cannot finish a short valid trip."""
from functools import lru_cache
@lru_cache(256)
def profiles(k):
    D=k.link;o,b,g=k.onions[0],k.plates[0],k.goals[0]
    def via(a,p):return min(max(D[a,c],D[c,p])+.25*(D[a,c]+D[c,p])for c in k.bridge)
    score={p:3*via(o,p)+via(b,p)+D[p,g]for p in k.pots}
    stock=[c for c in k.counters if c not in k.bridge and any(s in k.feed for s in k.dist[c])]
    return score,stock
# trigger, occupancy, width, bias to previous pot, target/pickup ratio,
# how early to offer plate, waiting rule, source handling.
CASES={
    'one':(9,1,1,4,.10,20,0,0),
    'two':(9,1,0,6,.18,20,1,0),
    'near':(9,1,0,4,.06,20,0,0),
    'pull':(9,1,1,5,.30,14,1,0),
    'early':(9,2,0,7,.10,13,1,1),
    'late':(9,1,1,6,.10,6,2,1),
    'flex':(9,1,1,4,.24,16,3,1),
    'cover':(9,1,0,4,.18,16,2,2)}
class Pace:
    def __init__(self):
        self.prev=None;self.mate=self.hold=self.quiet=0
        self.ready=False;self.eta=0;self.delay=0;self.toggle=0
        self.since=0;self.meals=0
    def act(self,k,z,i,t,cfg):
        s,q,h,v,ts,items=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        stock=dict(items);d,kf,D=k.dist,k.first,k.link
        if self.prev is not None:
            self.mate=self.mate+1 if v==self.prev[3-i]else 0
            self.hold=self.hold+1 if h==self.prev[i+2]else 0
            self.quiet=self.quiet+1 if ts==self.prev[4] and v==self.prev[3-i]else 0
            if self.prev[3-i]==9 and v==1:self.meals+=1
        self.prev=z
        raw=[(p,u)for p,u in zip(k.pots,ts)if u>20]
        hot=[(p,u)for p,u in zip(k.pots,ts)if u<=20]
        if not self.ready:
            if v==3 and raw:
                if self.mate==0:self.eta=min(d[p][q]for p,u in raw)
                self.delay=self.mate+min(d[p][q]for p,u in raw)-self.eta
            else:self.delay=0
            if (v==3 and raw and self.mate>=cfg[0] and self.delay>=5
                or v==5 and min(ts)==0 and self.mate>=cfg[0]+4
                or v==1 and self.quiet>=cfg[0]+11 and items):
                self.ready=True
            else:return None
        self.since+=1
        score,private=profiles(k)
        free=[c for c in k.bridge if c not in stock]
        onions=[c for c,a in items if c in k.bridge and a==3]
        plates=[c for c,a in items if c in k.bridge and a==5]
        o,b,g=k.onions[0],k.plates[0],k.goals[0]
        need=sum(u-20 for p,u in raw); pending=(v==3)+len(onions); covered=len(plates)+(v==5)
        due=len(hot)>covered and (min(ts)<=cfg[5]or need<=pending or pending>0 or t>=365)
        extra=6-need+pending-3*covered
        if not due and cfg[7] and not covered and extra>=4 and hot:due=True
        stalled=self.mate>=8 and v==3 and raw or self.mate>=12 and v==5 and hot and min(ts)==0
        if h==1:
            if stalled and cfg[6] in(1,3)and onions:
                return kf[min(onions,key=lambda c:d[c][s])][s]
            if self.quiet>=14 and v==1:
                urgent=plates if hot and plates else onions
                if urgent:return kf[min(urgent,key=lambda c:d[c][s])][s]
            src=b if due else o
            if not due:
                extra_stock=[c for c,a in items if a==3 and c in private]
                if extra_stock:
                    c=min(extra_stock,key=lambda c:d[c][s])
                    if d[c][s]<d[src][s]+3:src=c
            u=kf[src][s]
            if u==5 and not due:
                if pending>=need and not (v==5 and pending==0):return 4
                if len(onions)>=cfg[1]:return 4
                if cfg[6]==0 and v==3:return 4
                if cfg[6]==2 and stalled:return 4
            return u
        if not free:return 4
        if h==3:
            if (need<=pending and v not in (5,9)or len(onions)>=cfg[1]):
                if due:
                    c=min((x for x in private if x not in stock),key=lambda x:d[x][s],default=None)
                    if c is not None:return kf[c][s]
                if self.hold<15 or pending>=need:return 4
            if v==3 and cfg[6]==1 and self.mate>=9 and self.hold<15:return 4
            goals=raw
        else:
            if not hot and self.hold<8:return 4
            goals=hot
        if not goals:
            target=min(free,key=lambda c:d[c][q]+min(D[c,p]for p in k.pots))
        else:
            # Anticipate the trip that has already started, then serve the next task.
            future=goals
            if h==3 and v==3 and len(raw)>1:
                first=min(raw,key=lambda x:d[x[0]][q]+3*(x[1]-21))
                if first[1]==21:future=[x for x in raw if x!=first]
            if h==5:
                p=min(hot,key=lambda x:max(d[x[0]][q],x[1]+1)+D[x[0],g])[0]
            else:
                p=min(future,key=lambda x:cfg[3]*(x[1]-21)+.22*score[x[0]]+.18*d[x[0]][q])[0]
            def penalty(c):
                return D[c,p]+cfg[4]*d[c][s]+(.24 if cfg[2] else .03)*d[c][q]+(.14 if cfg[7] else 0)*D[c,o]
            target=min(free,key=penalty)
        u=kf[target][s]
        if h==3 and u==5 and self.hold<14 and v==3 and (cfg[6]==1 or cfg[6]==2 and self.mate>=5):return 4
        return u

