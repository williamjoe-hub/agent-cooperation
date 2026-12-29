"""Reserve the exit of a one-lane branch until its occupant can back out."""
from functools import lru_cache
from dynamics import encode
from work13 import area,enact

MODE=1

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
        self.n=self.stale=self.collisions=self.hold=0
        self.path=[]
        self.visits={}
    def observe(self,k,z,i):
        self.n+=1
        if self.old is not None:
            if self.old[2:]!=z[2:]:
                self.stale=self.collisions=0
                self.visits.clear();self.path=[]
            else:
                self.stale+=1
                if k.moves[self.old[i]][self.last]//4!=z[i]//4:self.collisions+=1
        key=z[i]//4,z[1-i]//4
        self.visits[key]=self.visits.get(key,0)+1
        self.old=z
    def proposal(self,k,z,i):
        adj,ways=topology(k)
        s,q=z[i],z[1-i];c=s//4;b=q//4
        if self.path:
            fixed,a=self.path.pop()
            if fixed==c and k.moves[s][a]//4!=b:return a
            self.path=[]
        if MODE in (9,10,11,12,13):
            if self.stale<20 or self.collisions<2:return
            if z[2+i]==9:
                if MODE==13:return
                if (self.stale<28 and MODE==10) or (self.stale<14 and MODE==11):return
                p=min(k.goals,key=lambda t:k.dist[t][s])
                return k.first[p][s]
            if MODE in (11,12):return
            if z[2+i]!=1 and self.stale<55:return
            if z[2+i]!=1 and MODE==10:return
        if MODE>=3:
            if c not in ways or len(ways[c])!=1:return
            if MODE==3 and self.stale<28:return
            if MODE==4 and self.stale<45:return
            if MODE==5 and (self.stale<20 or z[2+i]!=1):return
            if MODE==6 and (self.stale<13 or z[2+i]!=1):return
            if MODE==7 and (self.stale<32 or z[2+i]!=1):return
            if MODE==8 and (self.stale<38 or z[2+i]==1):return
            targets=goals(k,z[2+i],z[4])
            if not targets:return
            if any(k.first[f][s]==5 for f in targets):return
            path,x,prev=ways[c][0]
            a=path[0];u=k.moves[s][a]
            if not all(k.dist[f][u]<k.dist[f][s] for f in targets):return
            if self.stale<60 and self.collisions<2:return
            return a
        if self.stale<10 or (self.collisions<2 and self.visits[c,b]<5):return
        if not ways.get(c):return
        goals_now=goals(k,z[2+i],z[4])
        if not goals_now:return
        # Nothing here is worth waiting for if every goal is on the other side.
        def cost(x):return min(k.dist[p][x]for p in goals_now)
        if any(k.first[p][s]==5 for p in goals_now):return
        if len(ways[c])==1:
            (path,x,_),=ways[c]
            a=path[0]
            if cost(k.moves[s][a])<cost(s):
                self.to_exit=True
            else:return
            return a
        if MODE==1:return
        if self.collisions<2 or self.stale<15:return
        near=[d for d in ways[c]if k.moves[s][d[0][0]]//4==b]
        if not near:return
        path,junction,incoming=next(d for d in ways[c]if d not in near)
        theirs=goals(k,z[3-i],z[4])
        def parking(d):
            a,x=d
            return (min((k.dist[p][4*x]for p in theirs),default=0)-.35*cost(4*x),a)
        _,a=max(parking(d)for d in adj[junction] if d[1]!=incoming)
        seq=[];u=s
        for act in path+(a,4,4):
            seq.append((u//4,act));u=k.moves[u][act]
        self.path=list(reversed(seq[1:]))
        return path[0]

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

