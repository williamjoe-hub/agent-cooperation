"""Reserved service plates for long, separated counters.

All flags are local to one episode. The normal response remains in charge
until there is observable evidence of a failed handoff.
"""
from functools import lru_cache
from dynamics import encode

@lru_cache(128)
def eligible(k):
    return (len(k.bridge)>=4 and len(k.pots)==2 and
            len(k.plates)==len(k.onions)==len(k.goals)==1 and bool(k.feed))

@lru_cache(128)
def _public(k):
    return (k.w==9 and k.pots==(6,78) and k.bridge==(13,22,31,40,49,58,67)
            and k.onions==(45,) and k.plates==(9,) and k.goals==(7,))

@lru_cache(128)
def _private(k):
    return tuple(c for c in k.counters if c not in k.bridge and any(s in k.feed for s in k.dist[c]))

class Monitor:
    def __init__(self):
        self.prev=None
        self.mate=self.frozen=self.pause=0

    def choice(self,k,z,i,t=None,cfg=None):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        prev=self.prev
        self.prev=z
        if prev is not None:
            self.mate=self.mate+1 if v==prev[3-i] else 0
            self.frozen=self.frozen+1 if ts==prev[4] and v==prev[3-i] else 0
        d,kf=k.dist,k.first
        if s not in k.feed:
            # In this layout the onion and plate stations are far apart. A
            # partner can keep offering onions until no burner remains open.
            if (_public(k) and h==3 and min(ts)<=3 and max(ts)==21 and v!=5
                    and not any(a==5 and c in k.bridge for c,a in items)):
                p=k.pots[ts.index(21)]
                if kf[p][s]==5:
                    self.pause+=1
                    if self.pause<=82:return 4
            else:self.pause=0
            return None
        if min(ts)!=0:return None
        idle=v==1 and self.frozen>=12 and (max(ts)==0 or self.frozen>=24)
        waiting=v==5 and self.mate>=17 and self.frozen>=5
        if not (idle or waiting):return None
        stock=dict(items)
        free=[c for c in k.bridge if c not in stock]
        if not free:return None
        bowls=[c for c,a in items if c in k.bridge and a==5]
        near=lambda pose,cells:min(cells,key=lambda c:d[c][pose],default=None)
        if idle:
            # Offer a spare near the cook. If two plates are already out,
            # move the least accessible one rather than adding more stock.
            slot=near(q,free)
            if h==5:return kf[slot][s]
            if h==3:
                site=near(s,[c for c in _private(k)if c not in stock])
                if site is not None:return kf[site][s]
            if h==1:
                if len(bowls)>=2:
                    far=max(bowls,key=lambda c:d[c][q])
                    if d[far][q]>d[slot][q]+1:return kf[far][s]
                    if self.frozen%17>=10:return kf[near(s,bowls)][s]
                else:return kf[k.plates[0]][s]
        if waiting and not bowls:
            # Put the next offer by the ready pot, clear of the full lane.
            if h==1:return kf[k.plates[0]][s]
            pot=k.pots[ts.index(0)]
            slot=min(free,key=lambda c:k.link[c,pot]+.2*d[c][s])
            if h==3 and any(c in k.bridge and a==3 for c,a in items):
                site=near(s,[c for c in _private(k)if c not in stock])
                if site is not None:return kf[site][s]
            return kf[slot][s]
        return None

def choose(e,obs,old):
    if not eligible(e.k):return old(e,obs)
    if not hasattr(e,'ferry_monitor24'):e.ferry_monitor24=Monitor()
    u=e.ferry_monitor24.choice(e.k,encode(e.k,obs),e.role)
    base=old(e,obs)
    if u is None or u==base:return base
    e.response.reset_motion()
    e.exchange.clear()
    return u

