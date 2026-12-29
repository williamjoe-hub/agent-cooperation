"""Reserve the exit of a one-lane branch until its occupant can back out."""
from functools import lru_cache
from dynamics import encode
from work13 import area,enact



@lru_cache(512)
def topology(k):
    # Path from every corridor position to each possible junction.
    adj={c:[(a,t//4)for a,t in enumerate(k.moves[4*c][:4])if t//4!=c] for c in k.floor}
    def routes(c):
        ways=[]
        for a,x in adj[c]:
            prev=c;p=(a,)
            while len(adj[x])==2 and x!=c:
                cmd,t=next((cmd,t)for cmd,t in adj[x]if t!=prev)
                prev,x=x,t;p+=(cmd,)
            if len(adj[x])>=3:ways.append((p,x,prev))
        return ways
    return adj,{c:routes(c)for c in adj if len(adj[c])<=2}

def goals(k,h,t):
    if h==9:return k.goals
    if h==5:return tuple(p for p,u in zip(k.pots,t)if u<=20)
    if h==3:return tuple(p for p,u in zip(k.pots,t)if u>20)
    return (k.onions if max(t)>20 else ())+ (k.plates if min(t)<=20 else ())

class Monitor:
    def __init__(self):
        self.old=None
        self.stale=self.collisions=0
        self.last=4

    def observe(self,k,z,i):
        if self.old is not None:
            if self.old[2:]!=z[2:]:
                self.stale=self.collisions=0
            else:
                self.stale+=1
                if k.moves[self.old[i]][self.last]//4!=z[i]//4:self.collisions+=1
        self.old=z

    def proposal(self,k,z,i):
        if self.stale<20:return
        s=z[i];h=z[2+i]
        if self.collisions<2:return
        if h==9:
            if self.stale<28:return
            p=min(k.goals,key=lambda t:k.dist[t][s])
            return k.first[p][s]
        if h!=1:return
        paths=topology(k)[1].get(s//4,())
        if len(paths)!=1:return
        targets=goals(k,h,z[4])
        if not targets or any(k.first[f][s]==5 for f in targets):return
        # No reachable passing bay on this side. Follow the only way out
        # without yielding the gained tile until the other cook finds a bay.
        a=paths[0][0][0]
        u=k.moves[s][a]
        if all(k.dist[f][u]<k.dist[f][s] for f in targets):return a

def choose(e,obs,old):
    if area(e.k) not in (2,3):return old(e,obs)
    if not hasattr(e,'room23'):e.room23=Monitor()
    r=e.room23
    z=encode(e.k,obs)
    r.observe(e.k,z,e.role)
    b=r.proposal(e.k,z,e.role)
    if b is not None:r.last=enact(e,b)
    else:r.last=old(e,obs)
    return r.last

