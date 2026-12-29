"""Reserve an isolated ingredient aisle and serve from the opposite face of its pots."""
from functools import lru_cache
from dynamics import encode
from robust import journeys
from work13 import area,enact
import aisle25,rapid25,carriage25
MODE=0

@lru_cache(64)
def aisle(k):
    if area(k)!=3 or len(k.onions)!=1:return
    neighbors,steps,lanes=aisle25.lanes(k)
    onion=k.onions[0]
    faces=tuple(onion+delta for delta in steps if onion+delta in k.floor)
    for chain,depth,dist,has_onion in lanes:
        if not has_onion or len(chain)<3:continue
        gate=chain[-1]
        inside=set(chain[:-1])
        targets=tuple(x for x in faces if x in inside)
        if not targets:continue
        if max(depth[x]for x in targets)<2:continue
        alternate=any(x not in inside for x in faces)
        via=journeys(k,4*gate,chain[-2])
        if not all(any(c in via for c in row)for row in (k.plates,k.pots,k.goals)):continue
        exterior_pots=tuple(p for p in k.pots if p in via)
        return neighbors,steps,gate,inside,chain[-2],depth,dist,alternate,exterior_pots

class History:
    def __init__(self):
        self.a=4
        self.z=None
        self.n=self.taken=self.filled=self.err=self.linger=0
        self.last_job=0
        self.reserve=0
        self.keep=None
        self.mode=0
        self.redirect=False
        self.ally=0
    def observe(self,k,z,i,inside):
        old=self.z
        self.z=z
        self.n+=1
        if old is None:return
        j=1-i
        if old[j]//4 in inside and old[j+2]==1 and z[j+2]==3:
            self.taken+=1
            self.last_job=self.n
        if old[j+2]==3 and z[j+2]==1 and any(t>20 and u<t for t,u in zip(old[4],z[4])):
            self.filled+=1
            self.last_job=self.n
        if z[2+i]!=old[2+i]:
            self.keep=None
            self.err=0
            self.ally=0
        movement=k.moves[old[i]][self.a]//4
        self.err=self.err+1 if movement!=z[i]//4 else max(0,self.err-1)
        self.linger=self.linger+1 if z[j]//4==old[j]//4 else 0
        self.reserve=max(0,self.reserve-1)
        return old

def path(k,s,y,inside,inner,dest,block):
    rows=[]
    for ban in (inner if s//4 not in inside else -1,y,-1):
        for c,priority,wait in dest:
            for q,seq in journeys(k,s,ban).get(c,()):
                if q//4 in inside:continue
                u=s
                for a in seq:
                    v=k.moves[u][a]
                    if u//4 not in inside and v//4 in inside:break
                    if block and v//4==y:break
                    u=v
                else:
                    cost=max(len(seq),wait+1)+priority
                    a=seq[0] if seq!=(5,)or wait<=0 else 4
                    rows.append((cost,len(seq),seq,c,a))
        if rows:return min(rows)[-1]
        if not block:return
    return

def wait(k,s,y,inside,gate,neighbors,steps):
    x=s//4
    if x in inside:return
    if x!=gate:
        if x not in neighbors[gate]:return
        if y in inside or y not in neighbors[x]:return 4
    options=[p for p in neighbors[x] if p not in inside and p!=y]
    if not options:return
    c=min(options,key=lambda p:(p==gate,min(k.dist[d][4*p] for d in k.plates),-len(neighbors[p])))
    return steps.index(c-x)

def attempt(k,z,i,r,left):
    geometry=aisle(k)
    if geometry is None or left<3:return
    neighbors,steps,gate,inside,inner,depth,dist,alt,pots=geometry
    if alt and MODE not in (3,4,5,6,7):return
    old=r.observe(k,z,i,inside)
    s,q,h,v,timers,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    cooking=[(p,t)for p,t in zip(k.pots,timers)if t<=20 and p in pots]
    facing=old is not None and dist[y]<dist[old[1-i]//4]
    closer=dist[y]<=len(inside) and facing
    if y in inside and v in (1,3):
        r.reserve=max(r.reserve,6)
    if v==1 and y not in inside and dist[y]<=3 and (closer or y==gate):
        r.reserve=max(r.reserve,dist[y]+5)
    if v in (5,9) or r.linger>13 or r.n-r.last_job>45 and r.n>50:r.reserve=0
    if r.taken and r.n-r.last_job<20 and v in (1,3):r.reserve=max(r.reserve,3)
    if MODE in (1,4,6)and not r.taken and r.n-r.last_job>=20:r.reserve=0
    guarded=r.reserve>0 or MODE in (2,5,7) and r.taken and r.n-r.last_job<31 and v not in (5,9)
    if r.err>=3:return
    if h==9 and (guarded or MODE not in (1,6)):
        return path(k,s,y,inside,inner,[(c,0,0) for c in k.goals],r.err>0)
    if h==5 and cooking and (guarded or MODE not in (1,6)):
        return path(k,s,y,inside,inner,[(p,.6*min(k.link[p,g]for g in k.goals),t) for p,t in cooking],r.err>0)
    if h==1 and (cooking or (min(timers)==21 and v==3 and guarded)):
        if v==5 and len(cooking)==1:return
        if v==9 and not guarded:return
        if not guarded and MODE in (1,6):return
        dest=[(c,0,0) for c in k.plates]+[(c,-1 if w==5 else -30,0)for c,w in it if w in (5,9)]
        return path(k,s,y,inside,inner,dest,r.err>0)
    if not guarded or h not in (1,5):return
    if alt and h==1:
        if MODE in (4,6,7) and x not in inside:return path(k,s,y,inside,inner,[(k.onions[0],0,0)],r.err>0)
        if x not in (gate,inner):return
    if x in inside and (y in inside and depth[x]<depth[y]or y!=gate and facing):
        nextcell=next(c for c in neighbors[x]if depth.get(c,99)<depth[x])
        return steps.index(nextcell-x)
    if x==gate or x not in inside and y in inside:
        return wait(k,s,y,inside,gate,neighbors,steps)
    return

def choose(e,obs,old):
    rapid25.enable(e)
    carriage25.enable(e)
    if not hasattr(e,'supply25'):e.supply25=History()
    r=e.supply25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=aisle25.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

