"""Partial corrections under prolonged isolated work and excess visible inventory."""
from functools import lru_cache
from dynamics import encode
@lru_cache(256)
def profiles(k,feed):
    private=[c for c in k.counters if c not in k.bridge and any((s in k.feed)==feed for s in k.dist[c])]
    return tuple(private)
# receiver plate overstock mode, sender onion mode, sender plate mode, delay; final-onion pause.
SETTINGS={
    's1':(1,1,1,9,45),
    's2':(2,2,2,11,45),
    's3':(3,3,1,14,45),
    's4':(4,1,2,16,45),
    's5':(1,2,3,13,45),
    's6':(2,1,1,10,45),
    's7':(0,3,1,20,54),
    's8':(0,2,1,18,54),
    's9':(0,0,1,19,54),
    's10':(0,4,1,17,54),
    's11':(0,5,1,20,54),
    's12':(5,3,1,22,54)}
class Monitor:
    def __init__(self):
        self.prev=None;self.mate=self.frozen=self.stuck=self.hold=self.delay=0
        self.eta=self.breaker=self.slow=self.phase=self.reroute=0
        self.avoid=None;self.lastplate=None
    def choice(self,k,z,i,t,cfg):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        prev=self.prev
        if prev:
            self.mate=self.mate+1 if v==prev[3-i]else 0
            self.hold=self.hold+1 if h==prev[2+i]else 0
            self.frozen=self.frozen+1 if ts==prev[4] and v==prev[3-i]else 0
            self.stuck=self.stuck+1 if ts==prev[4]else 0
        self.prev=z
        d,kf,D=k.dist,k.first,k.link
        stock=dict(items)
        free=[c for c in k.bridge if c not in stock]
        bowls=[c for c,a in items if a==5 and c in k.bridge]
        onions=[c for c,a in items if a==3 and c in k.bridge]
        raw=[p for p,u in zip(k.pots,ts)if u>20]
        ready=[p for p,u in zip(k.pots,ts)if u==0]
        if s in k.feed:
            goals=raw if v==3 else ready if v==5 else []
            if not goals:
                self.phase=0;self.eta=0;self.delay=0
                return None
            target=min(goals,key=lambda p:d[p][q])
            if self.mate==0 or self.eta==0:self.eta=d[target][q]
            self.delay=self.mate+d[target][q]-self.eta
            if self.mate<cfg[3]or self.delay<5:return None
            self.phase+=1
            near=min(free,key=lambda c:D[c,target]+.15*d[c][s],default=None)
            if v==5 and cfg[2]:
                if bowls:return None
                if h==1:return kf[k.plates[0]][s]
                if h==5 and near is not None:return kf[near][s]
                if h==3:
                    where=near
                    if cfg[2]==2 or onions:
                        where=min((c for c in profiles(k,True)if c not in stock),key=lambda c:d[c][s],default=near)
                    if where is not None:return kf[where][s]
                return None
            if v==3 and cfg[1]:
                if cfg[1] in(1,2):
                    if h==1 and onions:
                        source=min(onions,key=lambda c:d[c][s]);self.avoid=source
                        return kf[source][s]
                    if h==3:
                        if cfg[1]==1 and self.phase%18<=9:return 4
                        if near is not None:
                            options=[c for c in free if c!=self.avoid]
                            if options:near=min(options,key=lambda c:D[c,target]+.12*d[c][s])
                            return kf[near][s]
                    if h==1 and not onions:return kf[k.onions[0]][s]
                    return None
                if cfg[1]in (4,5):
                    if self.phase%25<11:
                        if h==3:return 4
                        if h==1 and onions:return kf[min(onions,key=lambda c:d[c][s])][s]
                        if h==1:return kf[k.onions[0]][s]
                    if cfg[1]==4:
                        if h==1 and not onions:return kf[k.onions[0]][s]
                        if h==3 and near is not None:return kf[near][s]
                        if h==1 and onions:return 4
                if cfg[1]in(3,5):
                    if bowls:return None
                    if h==1:return kf[k.plates[0]][s]
                    if h==5 and near is not None:return kf[near][s]
                    if h==3 and near is not None:return kf[near][s]
            return None
        # Receiver defers the last insertion if both burners are about to
        # become inaccessible and the partner still has no serving plate.
        if cfg[4] and h==3 and min(ts)==0 and max(ts)==21 and not bowls and v!=5:
            if kf[k.pots[ts.index(21)]][s]==5:
                self.breaker+=1
                if self.breaker<=cfg[4]:return 4
        else:self.breaker=0
        if cfg[0]==5 and min(ts)>20 and (h==5 or h==1 and bowls) and t<120:
            if h==5:
                available=[c for c in profiles(k,False)if c not in stock]
                if available:return kf[min(available,key=lambda c:d[c][s])][s]
            if h==1 and onions:return kf[min(onions,key=lambda c:d[c][s])][s]
            if h==1 and len(bowls)>=2:
                take=max(bowls,key=lambda c:D[c,k.onions[0]])
                return kf[take][s]
            if h==1 and free:
                wait=min(free,key=lambda c:D[c,k.onions[0]]+.12*d[c][s])
                return kf[wait][s]if kf[wait][s]!=5 else 4
            return 4
        if cfg[0]and cfg[0]!=5 and min(ts)>20:
            if h==5:
                if bowls or cfg[0] in (2,4):
                    available=[c for c in profiles(k,False)if c not in stock]
                    if available:return kf[min(available,key=lambda c:d[c][s])][s]
                if free:
                    target=min(free,key=lambda c:d[c][s]+.25*min(D[c,p]for p in k.pots))
                    return kf[target][s]
            if h==1 and bowls and not onions and v!=3:
                if len(bowls)>=2 and cfg[0]in (2,3):
                    c=min(bowls,key=lambda c:d[c][q])
                    return kf[c][s]
                if not free:return 4
                c=min(free,key=lambda c:D[k.onions[0],c]+.15*d[c][s])
                return kf[c][s]if kf[c][s]!=5 else 4
        return None

def selected(label):
    return SETTINGS[label]

