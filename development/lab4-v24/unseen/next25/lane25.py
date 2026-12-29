"""Reserve a narrow terminal lane for an approaching partner and clear trapped cooks."""
from functools import lru_cache
from work13 import area,enact
from dynamics import encode
from robust import journeys
import express25,united24
MODE=0

@lru_cache(128)
def geometry(k):
    steps=(-k.w,k.w,1,-1)
    neighbors={x:tuple(x+d for d in steps if x+d in k.floor)for x in k.floor}
    lanes=[]
    for c,exits in neighbors.items():
        if len(exits)!=1:continue
        chain=[c,exits[0]]
        while len(neighbors[chain[-1]])==2:
            u,v=neighbors[chain[-1]]
            chain.append(u if chain[-2]==v else v)
        if len(neighbors[chain[-1]])<3:continue
        gate=chain[-1]
        depth=dict(zip(reversed(chain),range(len(chain))))
        dist={gate:0}
        bfs=[gate]
        for u in bfs:
            for v in neighbors[u]:
                if v not in dist:
                    dist[v]=dist[u]+1
                    bfs.append(v)
        reach={obj:tuple(v for v in (obj+d for d in steps)if v in depth and v!=gate)
               for obj in k.onions+k.plates+k.pots+k.goals}
        lanes.append((chain,depth,dist,reach))
    return neighbors,steps,lanes

class History:
    def __init__(self):
        self.z=None
        self.a=4
        self.dry=self.err=self.contacts=self.n=0
        self.queue=[]
        self.cooldown=0
        self.good=0
    def see(self,k,z,i):
        old=self.z
        self.z=z
        if old is None:return None
        self.n+=1
        self.cooldown=max(0,self.cooldown-1)
        if old[2:]!=z[2:]:
            self.err=0
            self.dry=0
        else:self.dry+=1
        self.err+=int(k.moves[old[i]][self.a]//4!=z[i]//4)
        return old
    def commit(self,k,s,path):
        self.queue=[]
        for a in path:
            self.queue.append((s//4,a))
            s=k.moves[s][a]
        self.queue.reverse()
        self.cooldown=len(path)+2
    def advance(self,k,x,y):
        if self.queue:
            cell,a=self.queue.pop()
            if x==cell and k.moves[x*4][a]//4!=y:return a
            self.queue.clear()

def escape(k,z,i,old,r):
    neighbors,steps,lanes=geometry(k)
    s,q,h,v,timers,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    for chain,depth,dist,reach in lanes:
        gate=chain[-1]
        inner=chain[-2]
        if x not in depth:continue
        if y in depth and depth[y]>depth[x]:
            # Stay clear until the deeper actor leaves the lane.
            n=(5,3,7,4,5,4,4,7)[MODE]
            if not (r.dry>=n and r.err>=2):continue
            route=list(chain[chain.index(x)+1:])
            side=[c for c in neighbors[gate]if c!=inner]
            if v==9:want=k.goals
            elif v==3:want=tuple(p for p,t in zip(k.pots,timers)if t>20)
            elif v==5:want=tuple(p for p,t in zip(k.pots,timers)if t<=20)
            else:want=k.plates if min(timers)<10 else k.onions
            if not want:want=k.onions
            aside=max(side,key=lambda c:(min(k.dist[p][4*c]for p in want),len(neighbors[c])))
            route.append(aside)
            moves=tuple(steps.index(b-a)for a,b in zip([x]+route,route))
            return moves+(4,)*(min(5,depth[y])+1)
        if MODE not in (1,3,4,5,6):continue
        if x!=gate or y in depth or not reach[k.onions[0]]:continue
        if h!=1 or v!=1 or min(timers)<=12:continue
        if dist[y]>min(5,len(chain)+1):continue
        if old is not None and dist[old[1-i]//4]<dist[y]:continue
        if MODE in (1,5) and r.n<8:continue
        choices=[c for c in neighbors[x]if c!=inner and c!=y]
        if not choices:continue
        peer_from=min(choices,key=lambda c:k.dist[k.onions[0]][c*4]) if dist[y]>1 else y
        best=max(choices,key=lambda c:(abs(c%k.w-y%k.w)+abs(c//k.w-y//k.w),len(neighbors[c]),c!=peer_from))
        linger=max(2,dist[y]+1)
        return (steps.index(best-x),)+(4,)*linger

def attempt(k,z,i,r,left):
    if area(k)!=3 or not geometry(k)[-1] or left<3:return
    old=r.see(k,z,i)
    x,y=z[i]//4,z[1-i]//4
    a=r.advance(k,x,y)
    if a is not None:return a
    if r.cooldown:return
    p=escape(k,z,i,old,r)
    if p:
        r.commit(k,z[i],p)
        return r.advance(k,x,y)
def choose(e,obs,old):
    express25.enable(e)
    if not hasattr(e,'lane25'):e.lane25=History()
    r=e.lane25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=united24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

