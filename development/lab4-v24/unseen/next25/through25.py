"""Make space at the nearest junction when two cooks repeatedly meet in a through aisle."""
from functools import lru_cache
from dynamics import encode
from robust import journeys
from work13 import area,enact
import aisle25,rapid25,carriage25
MODE=0

@lru_cache(96)
def geometry(k):
    steps=(-k.w,k.w,1,-1)
    adjacent={x:tuple(x+d for d in steps if x+d in k.floor)for x in k.floor}
    narrow=set()
    for x,n in adjacent.items():
        if len(n)!=2:continue
        seen={x,n[0]}
        bfs=[n[0]]
        for u in bfs:
            for y in adjacent[u]:
                if y not in seen:
                    seen.add(y)
                    bfs.append(y)
        if n[1] not in seen:narrow.add(x)
    return adjacent,narrow,steps

@lru_cache(4096)
def exits(k,x,y):
    adj,narrow,steps=geometry(k)
    seen={x,y}
    bfs=[(x,(x,))]
    out=[]
    for u,path in bfs:
        if len(adj[u])>=3:
            spare=[c for c in adj[u]if c!=y and c not in path]
            if not spare:continue
            for c in spare:
                if c in narrow:continue
                out.append((path+(c,),len(adj[c]),len(spare)))
            if out and len(path)>1:break
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                bfs.append((v,path+(v,)))
    return tuple(out)

class History:
    def __init__(self):
        self.z=None
        self.a=4
        self.ours=self.theirs=self.fail=self.dry=self.n=0
        self.station=self.tried=self.wait=self.repeat=0
        self.visits={}
        self.path=[]
        self.hits=0
        self.ticks=[]
    def see(self,k,z,i):
        old=self.z
        self.z=z
        if old is None:return
        self.n+=1
        self.wait=max(0,self.wait-1)
        j=1-i
        x,y=z[i]//4,z[j]//4
        self.ours=self.ours+1 if z[2+i]==old[2+i]else 0
        self.theirs=self.theirs+1 if z[2+j]==old[2+j]else 0
        self.station=self.station+1 if y==old[j]//4 else 0
        self.dry=self.dry+1 if old[4]==z[4] else 0
        if not self.ours or not self.theirs:
            self.visits.clear()
            self.fail=0
            self.tried=0
            self.path.clear()
            self.ticks.clear()
        self.fail+=int(k.moves[old[i]][self.a]//4!=x)
        self.repeat=self.visits[(x,y)]=1+self.visits.get((x,y),0)
        self.ticks.append((x,y))
        if len(self.ticks)>12:self.ticks.pop(0)
    def next(self,k,x,y):
        if self.path:
            c,a=self.path.pop()
            if c==x and k.moves[x*4][a]//4!=y:return a
            self.path.clear()
    def commit(self,k,s,seq):
        self.path=[]
        for a in seq:
            self.path.append((s//4,a))
            s=k.moves[s][a]
        self.path.reverse()
        self.tried+=1
        self.fail=0
        self.wait=len(seq)+4
        self.visits.clear()

def retreat(k,x,y,ts,it,h,v,held,hold):
    adj,narrow,steps=geometry(k)
    jobs=aisle25.jobs(k,v,h,ts,it,held)
    future=[c for c,_,_ in jobs if c not in k.counters]or list(k.onions)
    routes=[]
    for path,degree,choices in exits(k,x,y):
        end=path[-1]
        avoid=min(k.dist[c][4*end]for c in future)

        fee=1.4*len(path)-.6*degree-avoid
        if x==end:continue
        acts=tuple(steps.index(b-a)for a,b in zip(path,path[1:]))
        routes.append((fee,len(path),acts))
    if not routes:return
    _,_,seq=min(routes)
    return seq+(4,)*hold

def attempt(k,z,i,r,left):
    if area(k)not in (2,3) or left<=3:return
    r.see(k,z,i)
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    a=r.next(k,x,y)
    if a is not None:return a
    if r.wait or r.fail<3 or r.repeat<2 or r.tried>=3:return
    adj,narrow,steps=geometry(k)
    if x not in narrow and y not in narrow and MODE not in (3,6):return
    if y not in adj[x] and not any(y in adj[u]for u in adj[x]):return
    duration=min(r.ours,r.theirs)
    required=(17,10,14,16,10 if v==9 or h==1 else 19,28,23,12)[MODE]
    if duration<required or r.repeat<3 and len(set(r.ticks))>=6:return
    if MODE in (2,4,7):
        alt=aisle25.detour(k,s,h,v,ts,it,y,r.theirs)
        if alt and alt[-1]==5 and len(alt)>1:
            r.commit(k,s,alt)
            return r.next(k,x,y)
    path=retreat(k,x,y,ts,it,h,v,r.theirs,2 if MODE in (0,3,4)else 4)
    if not path:return
    r.commit(k,s,path)
    return r.next(k,x,y)

def choose(e,obs,old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e,'through25'):e.through25=History()
    r=e.through25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=aisle25.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a


