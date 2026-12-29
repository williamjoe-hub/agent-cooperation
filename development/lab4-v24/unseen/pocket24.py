"""Body-aware peer release for single-exit aisles and counter cycles."""
from functools import lru_cache
from dynamics import encode
from work13 import area,enact
from robust import journeys

MODE=0
@lru_cache(64)
def chutes(k):
    graph={c:tuple((j,s//4)for j,s in enumerate(k.moves[4*c][:4])if s//4!=c)for c in k.floor}
    out={}
    for end,g in graph.items():
        if len(g)!=1:continue
        u=end;p=-1;seq=[]
        while len(graph[u])<=2:
            paths=[(a,t)for a,t in graph[u]if t!=p]
            if not paths:break
            a,v=paths[0];seq.append((u,a));u,p=v,u
        for j,(v,a) in enumerate(seq):
            out[v]=(a,u,j,tuple(x for x,b in seq)+(u,))
    return graph,out

class History:
    def __init__(self):
        self.prev=None;self.a=4
        self.flat=self.hold=self.stuck=self.his=self.lost=self.bump=0
        self.spin=self.wrong=self.relief=0
        self.route=[]
        self.n=0
        self.visits={}
        self.exit=None
    def see(self,k,z,i):
        old=self.prev;self.prev=z
        if old is None:return
        self.n+=1
        j=1-i
        self.flat=self.flat+1 if old[4]==z[4] else 0
        self.hold=self.hold+1 if old[2+i]==z[2+i] else 0
        self.stuck=self.stuck+1 if old[i]//4==z[i]//4 else 0
        self.his=self.his+1 if old[j]//4==z[j]//4 else 0
        self.lost=self.lost+1 if old[2+j]==z[2+j] else 0
        self.bump=self.bump+1 if k.moves[old[i]][self.a]//4!=z[i]//4 else 0
        if self.stuck and self.a==5 and z[2+i]!=old[2+i]:self.spin+=1
        elif not self.stuck:self.spin=0
        if not self.flat:self.visits.clear()
        key=z[i]//4,z[j]//4
        self.visits[key]=1+self.visits.get(key,0)

def source(k,h,ts,it):
    if h==9:return k.goals
    if h==3:return tuple(p for p,t in zip(k.pots,ts) if t>20)
    if h==5:return tuple(p for p,t in zip(k.pots,ts) if t<=20)
    if min(ts)<=20:return k.plates+tuple(c for c,w in it if w==5)
    return k.onions+tuple(c for c,w in it if w==3)

def release(k,z,i,r,left):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    graph,inner=chutes(k)
    here,other=s//4,q//4
    entry=inner.get(here)
    if not entry or r.n<4 or left<2:return
    a,mouth,d,queue=entry
    if other not in queue or queue.index(other)<=d:return
    toward=k.moves[s][a]//4
    if r.exit is not None and (r.exit[0]!=mouth or r.n>r.exit[1]):
        r.exit=None
    if r.exit is None:
        if not (r.spin>=3 or r.bump>=3 or r.his>=6 and r.stuck>=5):return
        if min(ts)<=20 and r.flat<3 and h!=9:return
        r.exit=mouth,r.n+36
    herejobs=source(k,h,ts,it)
    free=journeys(k,s,other)
    if h!=1:
        cand=[(len(path),path,c)for c in herejobs for f,path in free.get(c,())]
        if cand:
            n,path,c=min(cand)
            if h!=5 or ts[k.pots.index(c)]<=n:
                return path[0]
        if v==1 and toward==other and len(graph[here])>1 and d>0 and r.flat>=6:
            # Put one onion down, step toward the blind end and hold the
            # pocket open while the other agent approaches the workstation.
            if h==3 and not any(w==3 for c,w in it if k.dist[c][s]<=2):
                tools=[(len(path),path,c)for c in k.counters if c not in dict(it) for f,path in free.get(c,()) if len(path)<=2]
                if tools:
                    _,path,c=min(tools)
                    return path[0]
    elif v==1:
        if d>0 and toward==other:
            for b,t in graph[here]:
                if t!=other:return b
        if any(w==3 and k.dist[c][q]<=2 for c,w in it)and r.his<5:return 4
        own=source(k,h,ts,it)
        cand=[(len(path),path,c)for c in own for f,path in free.get(c,())]
        if cand:
            n,path,c=min(cand)
            if n<=2:return path[0]
    return a

def attempt(k,z,i,r,left):
    r.see(k,z,i)
    return release(k,z,i,r,left)

def choose(e,obs,old):
    if area(e.k)!=3:return old(e,obs)
    if not hasattr(e,'pocket24'):e.pocket24=History()
    r=e.pocket24
    z=encode(e.k,obs)
    a=attempt(e.k,z,e.role,r,obs['remaining'])
    if a is None:r.a=old(e,obs)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a
