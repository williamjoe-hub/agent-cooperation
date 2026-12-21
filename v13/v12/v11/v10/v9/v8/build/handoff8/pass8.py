"""Candidate event-driven feeder/cook policies."""
from functools import lru_cache
from dynamics import encode
from cross import routes

def wrap(original, mode):
    def act(self, obs):
        k = self.k
        if k.bridge and self.expected is not None:
            z = encode(k, obs)
            if not self.active or self.expected != z:
                if str(mode).startswith('r_'):
                    import rescue8
                    a=original(self,obs)
                    sug=rescue8.act(self,z,obs['remaining'],a,mode[2:])
                    if sug!=a:
                        self.response.reset_motion()
                    return sug
                self.active=False
                return suggest(self,z,obs['remaining'],mode)
        return original(self,obs)
    return act

def suggest(ep,z,rem,mode):
    k,i=ep.k,ep.role
    if isinstance(mode,tuple):
        import relay8
        if z[i] in k.feed:return relay8.supply(k,z,i,rem,mode)
        mode='late'
    if z[i] in k.feed:return provide(k,z,i,rem,mode)
    return receive(k,z,i,rem,mode)

@lru_cache(1024)
def prep(k):
    placement={}
    prices={}
    for p in k.pots:
        for t,stations in ((3,k.onions),(5,k.plates)):
            placement[t,p]=min(max(min(k.link[q,b] for q in stations),k.link[b,p]) for b in k.bridge)
        prices[p]=3*placement[3,p]+placement[5,p]+min(k.link[p,g] for g in k.goals)
    return prices

def provide(k,z,i,rem,mode):
    d,L,F=k.dist,k.link,k.first
    s,u,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    pots=k.pots
    cap=sum(max(0,t-20) for t in ts)
    count=sum(t<=20 for t in ts)
    onions=sum(t==3 for b,t in items)+(v==3)
    plates=sum(t==5 for b,t in items)+(v==5)
    partial=max((23-t for t in ts if t>20),default=0)
    close=partial+onions>=3
    want_plate=plates<count or (mode not in ('late','busy') and close and plates==count and count<2)
    free=[b for b in k.bridge if b not in dict(items)]
    if h==1:
        stations=k.plates if want_plate else k.onions
        target=min(stations,key=lambda b:d[b][s])
        action=F[target][s]
        if action==5 and (not free or (not want_plate and (onions>=max(1,min(2,cap)) or cap==0 or (count and partial+onions>=2 and mode=='solo')))):return 4
        return action
    if not free:return 4
    if h==3 and (cap<=onions or (mode=='solo' and count and partial+onions>=2)):return 4
    if h==5 and plates>=count:return 4
    choices=[(p,t) for p,t in zip(pots,ts) if (h==3)==(t>20)]
    if not choices:return 4
    price=prep(k)
    if mode=='near':
        score=lambda b:d[b][s]+1.1*min(L[b,p] for p,t in choices)
    elif mode=='busy':
        score=lambda b:d[b][s]+1.01*k.relay[b]
    else:
        def score(b):
            st=d[b][s]
            return min((max(st,L[b,p])+0.45*(st+L[b,p]) + (0.20*price[p] + 2.5*(t-21) if h==3 else 0.3*t) + 0.15*d[b][u]) for p,t in choices)
    target=min(free,key=score)
    return F[target][s]

def receive(k,z,i,rem,mode):
    d,L,F=k.dist,k.link,k.first
    s,u,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    cooks=[(p,t) for p,t in zip(k.pots,ts) if t<=20]
    avail=[(p,t) for p,t in zip(k.pots,ts) if t>20]
    price=prep(k)
    if h==9:return F[min(k.goals,key=lambda g:d[g][s])][s]
    if h==3 and avail:
        target=min(avail,key=lambda pt:d[pt[0]][s]+4*(pt[1]-21)+0.22*price[pt[0]])[0]
        return F[target][s]
    if h==5 and cooks:
        target=min(cooks,key=lambda pt:max(d[pt[0]][s],pt[1]+1)+.3*min(L[pt[0],g] for g in k.goals)+pt[1]*.11)[0]
        return F[target][s]
    occ=dict(items)
    if h!=1:
        free=[b for b in k.counters if b not in occ and s in d[b]]
        if not free:return 4
        return F[min(free,key=lambda b:d[b][s]+(0 if b in k.bridge else 1))][s]
    loose=[(c,a) for c,a in items if s in d[c]]
    onion=[c for c,a in loose if a==3]
    dish=[c for c,a in loose if a==5]
    if avail and onion:
        o=min(onion,key=lambda b:d[b][s]+min(L[b,p]+4*(t-21) for p,t in avail))
    if cooks and dish:
        p=min(dish,key=lambda b:d[b][s]+min(L[b,p]+.25*t for p,t in cooks))
        if not (avail and onion) or min(ts)<=d[p][s]+min(L[p,q] for q,t in cooks)+(0 if mode=='late' else 3):return F[p][s]
    if avail and onion:return F[o][s]
    if cooks and dish:return F[p][s]
    free=[b for b in k.bridge if b not in occ]
    if free:
        b=min(free,key=lambda b:d[b][u]+(.0 if mode=='busy' else .6)*k.relay[b])
        return F[b][s] if F[b][s]!=5 else 4
    return 4



