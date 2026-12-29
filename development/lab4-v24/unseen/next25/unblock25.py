"""A repeated contested station. Approach from a different unblocked side."""
from functools import lru_cache
from dynamics import encode
from work13 import area,enact
from robust import journeys
import express25,united24
MODE=0

@lru_cache(4096)
def exits(k,s,y):
    # One shortest path to every reachable side of the contested cell.
    todo=[(s,())]
    seen={s//4,y}
    acc=[]
    for u,p in todo:
        for a,v in enumerate(k.moves[u][:4]):
            cell=v//4
            if cell==y:acc.append((u//4,p,a))
            if cell in seen:continue
            seen.add(cell)
            todo.append((v,p+(a,)))
    return tuple(acc)

def productive(a,b):
    if not a:return False
    if any(t>20 and u<t for t,u in zip(a[4],b[4])):return True
    return any((a[v],b[v])in ((5,9),(9,1))for v in (2,3))

class History:
    def __init__(self):
        self.z=None
        self.a=4
        self.n=self.still=self.held=self.own=self.failure=self.dry=self.facing=0
        self.queue=[]
        self.wait=0
        self.stations={}
        self.leaks={}
        self.routes={}
        self.active=False
        self.retries=0
        self.remembered=None
        self.side=None
        self.attempted=set()
    def see(self,k,z,i):
        old=self.z
        self.z=z
        if old is None:return
        self.n+=1
        j=1-i
        x,y=old[i]//4,old[j]//4
        s,q=z[i]//4,z[j]//4
        desired=k.moves[old[i]][self.a]//4
        event=productive(old,z)
        self.held=self.held+1 if z[2+j]==old[2+j]else 0
        self.own=self.own+1 if z[2+i]==old[2+i]else 0
        self.still=self.still+1 if y==q else 0
        self.facing=self.facing+1 if s==x else 0
        self.dry=0 if event else self.dry+1
        if y!=q:
            self.leaks[y,q]=1+self.leaks.get((y,q),0)
            if s==y and x!=s:
                self.routes[y,x]=1+self.routes.get((y,x),0)
        if y==q and s!=desired:
            self.failure+=1
            self.stations[y,x]=1+self.stations.get((y,x),0)
        elif y!=q or event or not self.own:
            self.failure=0
        if y!=q or not self.held or not self.own or event:
            self.queue.clear()
            self.retries=self.wait=0
            self.active=False
        if self.wait:self.wait-=1

def stations(k,s,h,ts,it):
    if h==9:return k.goals
    if h==3:return tuple(p for p,t in zip(k.pots,ts)if t>20)
    if h==5:return tuple(p for p,t in zip(k.pots,ts)if t<=20)
    targets=tuple(c for c,w in it if w==9)
    if targets:return targets
    if min(ts)<=5:return k.plates+tuple(c for c,w in it if w==5)
    if max(ts)>20:return k.onions+tuple(c for c,w in it if w==3)
    return k.plates+tuple(c for c,w in it if w==5)

def alternate(k,s,h,ts,it,y):
    dest=stations(k,s,h,ts,it)
    paths=journeys(k,s,y)
    return min((p for c in dest for _,p in paths.get(c,())),key=len,default=None)

def attempt(k,z,i,r,left):
    if area(k)<0:return
    r.see(k,z,i)
    if left<=2 or r.n<10:return
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    if r.queue:
        cell,a=r.queue.pop()
        if x==cell:return a
        r.queue.clear()
    if r.wait:return
    if not r.active:
        n=(10,6,8,9,5,7,6,12)[MODE]
        if r.still<n or r.dry<n+4 or r.held<n+2 or r.own<6 or r.failure<4:return
        r.active=True
    if MODE in (2,3,4,6):
        alt=alternate(k,s,h,ts,it,y)
        if alt and len(alt)>1 and r.retries<2:
            r.retries+=1
            trace=[];u=s
            for a in alt[:-1]:
                trace.append((u//4,a))
                u=k.moves[u][a]
            r.wait=len(trace)+2
            r.queue=list(reversed(trace))
            return r.queue.pop()[1]
    slots=exits(k,s,y)
    if not slots:return
    candidates=[]
    for cell,path,b in slots:
        debt=r.stations.get((y,cell),0)
        hits=r.routes.get((y,cell),0)
        risk=r.leaks.get((y,cell),0)
        score=debt+len(path)*.12+5*risk-11*hits
        if cell==x and (MODE in (0,2,5,7) or r.retries%2==0):score+=150
        candidates.append((score,len(path),cell,path,b))
    _,_,cell,path,b=min(candidates)
    if not path and len(slots)==1:
        free=[(u//4,a)for a,u in enumerate(k.moves[s][:4])if u//4 not in (x,y)]
        if not free:return
        _,a=min(free)
        path=(a,4,4,a^1)
    probe=(7,5,8,6,3,15,12,5)[MODE]
    trace=[];u=s
    for a in path+(b,)*probe:
        trace.append((u//4,a))
        if k.moves[u][a]//4!=y:u=k.moves[u][a]
    r.retries+=1
    r.wait=len(trace)+1
    r.queue=list(reversed(trace))
    return r.queue.pop()[1]

def choose(e,obs,old):
    express25.enable(e)
    if not hasattr(e,'unblock25'):e.unblock25=History()
    r=e.unblock25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=united24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        e.used25=getattr(e,'used25',0)+1
        r.a=enact(e,a)
    return r.a
