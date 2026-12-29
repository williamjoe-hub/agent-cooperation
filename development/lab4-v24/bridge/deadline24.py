"""Deadline-aware relay for separated cooking and supply stations."""
from functools import lru_cache
@lru_cache(256)
def private(k,feed):
    return tuple(c for c in k.counters if c not in k.bridge and any((s in k.feed)==feed for s in k.dist[c]))

class End:
    def __init__(self):
        self.live=False
        self.intent=None
        self.aim=None
        self.pickslot=None
        self.wait=0
    def act(self,k,z,i,t,cfg):
        s,q,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        limit,variant=cfg;time=400-t
        if time>limit:return None
        d,kf,D=k.dist,k.first,k.link
        tab=dict(items)
        b,o,g=k.plates[0],k.onions[0],k.goals[0]
        hot=[(p,u)for p,u in zip(k.pots,ts)if u<=20]
        raw=[(p,u)for p,u in zip(k.pots,ts)if u>20]
        shelves=[c for c in k.bridge if c not in tab]
        plates=[c for c,a in items if a==5 and c in k.bridge]
        onions=[c for c,a in items if a==3 and c in k.bridge]
        feed=s in k.feed
        count=len(hot)
        if not self.live:
            if not hot:return None
            if feed:
                if count<=len(plates)+(v==5):return None
                if v==9 and d[g][q]>=time:return None
            self.live=True
        if feed:
            if h==1:
                if count>len(plates)+(v==5):
                    return kf[b][s]
                if variant in (1,3) and time>=26 and raw and not onions and v!=3:
                    return kf[o][s]
                return kf[o][s] if variant>=2 and kf[o][s]!=5 else 4
            if h==3:
                if count>len(plates)+(v==5) and (time<=25 or onions or not raw or variant not in (1,3)):
                    empty=[c for c in private(k,True)if c not in tab]
                    if empty:return kf[min(empty,key=lambda c:d[c][s]+D[c,b])][s]
                if not shelves:return 4
                if raw and time>23 and variant in(1,3):
                    target=min(shelves,key=lambda c:d[c][s]+min(D[c,p]+4*(u-21)for p,u in raw))
                else:target=min(shelves,key=lambda c:d[c][s]+D[c,b])
                return kf[target][s]
            if h!=5 or not shelves:return 4
            if not hot:return kf[min(shelves,key=lambda c:d[c][s]+k.relay[c])][s]
            if self.aim not in shelves:
                best=10000
                for c in shelves:
                    chef=d[c][q]
                    if v==9:chef=d[g][q]+D[g,c]
                    elif v==3 and raw:
                        p,u=min(raw,key=lambda x:d[x[0]][q]+3*(x[1]-21))
                        chef=d[p][q]+D[p,c]
                    elif v==5:
                        chef=min(max(d[p][q],u+1)+D[p,g]for p,u in hot)+D[g,c]
                    ready=d[c][s]+i
                    start=max(chef,ready)
                    cost=min(max(start+D[c,p],u+1)+D[p,g]for p,u in hot)
                    score=cost+.16*ready+.10*chef+.15*min(D[c,p]for p,u in hot)
                    if variant==2:score=.9*ready+.35*chef+min(D[c,p]+.25*u for p,u in hot)
                    if score<best:best=score;self.aim=c
            u=kf[self.aim][s]
            if u==5:self.aim=None
            return u
        if h==9:return kf[g][s]
        if not hot:
            if not raw or time<=21:return 4
            if h==3:
                goal=min(raw,key=lambda x:(x[1],d[x[0]][s]+D[x[0],g]))[0]
                return kf[goal][s]
            if h==1 and onions:
                target=min(onions,key=lambda c:d[c][s]+min(D[c,p]+D[p,g]+4*(u-21)for p,u in raw))
                return kf[target][s]
            return 4
        if h==5:
            target=min(hot,key=lambda x:max(d[x[0]][s],x[1]+1)+D[x[0],g])[0]
            return kf[target][s]
        allplates=[c for c,a in items if a==5 and s in d[c]]
        if allplates:
            def finish(c):
                arrival=d[c][s]
                return min(max(arrival+D[c,p],u+1)+D[p,g]for p,u in hot)+.1*arrival
            target=min(allplates,key=finish)
        else:
            if not shelves:return 4
            if v==5:
                target=min(shelves,key=lambda c:d[c][q]+.04*d[c][s])
            else:
                target=min(shelves,key=lambda c:D[b,c]+.05*d[c][s])
        if h==3:
            if raw and (variant in(1,3)or time>=27):
                p,u=min(raw,key=lambda x:(x[1],d[x[0]][s]))
                if d[p][s]<=3 or u==21 and time>=d[p][s]+20+D[p,g]:return kf[p][s]
            opts=[c for c in private(k,False) if c not in tab]+[p for p,u in raw]
            if variant!=3:opts+=[c for c in shelves if c!=target]
            if not opts:return 4
            goal=min(opts,key=lambda c:d[c][s]+D[c,target]-.14*(c in k.pots))
            return kf[goal][s]
        if h==1 and variant==3 and raw and onions and time>=27:
            go=min(((d[c][s]+D[c,p],c,p)for p,u in raw if u==21 for c in onions),default=None)
            if go and go[0]+20+D[go[2],g]<=time:
                via=go[0]+D[go[2],target]
                if min(max(via+D[target,p],u+1)+D[p,g]for p,u in hot)<=time-7:return kf[go[1]][s]
        return kf[target][s]

