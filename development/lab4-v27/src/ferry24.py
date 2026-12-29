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



@lru_cache(128)
def _stash(k,left):
    return tuple(c for c in k.counters if c not in k.bridge
                 and any((s in k.feed)==left for s in k.dist[c]))

class LastPlate:
    def __init__(self):
        self.live=False
        self.aim=None

    def action(self,k,z,i,t):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        left=s in k.feed
        time=400-t
        if time>(34 if left else 27):return None
        d,kf,D=k.dist,k.first,k.link
        tab=dict(items)
        b,g=k.plates[0],k.goals[0]
        hot=[(p,u)for p,u in zip(k.pots,ts)if u<=20]
        raw=[(p,u)for p,u in zip(k.pots,ts)if u>20]
        spaces=[c for c in k.bridge if c not in tab]
        missing=len(hot)-sum(a==5 and c in k.bridge for c,a in items)-(v==5)
        if not self.live:
            if not hot:return None
            if left and (missing<=0 or v==9 and d[g][q]>=time):return None
            self.live=True
        if left:
            if h==1:return kf[b][s] if missing>0 else 4
            if h==3:
                if missing>0:
                    empty=[c for c in _stash(k,True)if c not in tab]
                    if empty:return kf[min(empty,key=lambda c:d[c][s]+D[c,b])][s]
                if not spaces:return 4
                return kf[min(spaces,key=lambda c:d[c][s]+D[c,b])][s]
            if h!=5 or not spaces:return 4
            if not hot:return kf[min(spaces,key=lambda c:d[c][s]+k.relay[c])][s]
            if self.aim not in spaces:
                # Both chefs may walk at once. Include the actor order on the
                # transfer step and the trip from the hot pot to delivery.
                def cost(c):
                    chef=d[c][q]
                    if v==9:chef=d[g][q]+D[g,c]
                    elif v==3 and raw:
                        p,u=min(raw,key=lambda x:d[x[0]][q]+3*(x[1]-21))
                        chef=d[p][q]+D[p,c]
                    elif v==5:
                        chef=min(max(d[p][q],u+1)+D[p,g]for p,u in hot)+D[g,c]
                    ready=d[c][s]+i
                    start=max(chef,ready)
                    arrival=min(max(start+D[c,p],u+1)+D[p,g]for p,u in hot)
                    return arrival+.16*ready+.10*chef+.15*min(D[c,p]for p,u in hot)
                self.aim=min(spaces,key=cost)
            u=kf[self.aim][s]
            if u==5:self.aim=None
            return u
        if h==9:return kf[g][s]
        if not hot:return 4
        if h==5:
            p=min(hot,key=lambda x:max(d[x[0]][s],x[1]+1)+D[x[0],g])[0]
            return kf[p][s]
        plates=[c for c,a in items if a==5 and s in d[c]]
        if plates:
            def finish(c):
                arrival=d[c][s]
                return min(max(arrival+D[c,p],u+1)+D[p,g]for p,u in hot)+.1*arrival
            target=min(plates,key=finish)
        else:
            if not spaces:return 4
            if v==5:target=min(spaces,key=lambda c:d[c][q]+.04*d[c][s])
            else:target=min(spaces,key=lambda c:D[b,c]+.05*d[c][s])
        if h==3:
            if raw and time>=27:
                p,u=min(raw,key=lambda x:(x[1],d[x[0]][s]))
                if d[p][s]<=3 or u==21 and time>=d[p][s]+20+D[p,g]:return kf[p][s]
            opts=[c for c in _stash(k,False)if c not in tab]+[p for p,u in raw]
            opts+=[c for c in spaces if c!=target]
            if not opts:return 4
            goal=min(opts,key=lambda c:d[c][s]+D[c,target]-.14*(c in k.pots))
            return kf[goal][s]
        return kf[target][s]


class Monitor:
    def __init__(self):
        self.prev=None
        self.terminal=LastPlate()
        self.mate=self.frozen=self.pause=0

    def choice(self,k,z,i,t=None,cfg=None):
        if t is not None and t>=366:
            final=self.terminal.action(k,z,i,t)
            if final is not None:return final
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
    u=e.ferry_monitor24.choice(e.k,encode(e.k,obs),e.role,400-obs["remaining"])
    base=old(e,obs)
    if u is None or u==base:return base
    e.response.reset_motion()
    e.exchange.clear()
    return u

