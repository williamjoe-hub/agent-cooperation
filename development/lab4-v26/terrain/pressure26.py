"""Resolve opposing traffic at a terminal aisle by never giving up progress toward its entrance."""
from functools import lru_cache
from aisle25 import lanes
from robust import journeys
from concert26 import Member, task
from dynamics import encode
from work13 import area

MODE=0

@lru_cache(48)
def pockets(k):
    if k.ring:return ()
    neighbors,moves,aisles=lanes(k)
    out=[]
    for chain,depth,dist,onion in aisles:
        gate=chain[-1]
        edges={x:moves.index(y-x)for x,y in zip(chain,chain[1:])}
        faces={c:min(depth[x]for x in chain[:-1]if c-x in moves)for c in k.pots+k.plates+k.onions+k.goals if any(c-x in moves for x in chain[:-1])}
        if not faces:continue
        out.append((gate,chain[-2],depth,dist,edges,faces))
    return tuple(out)
def want(k,h,v,ts):
    if h==9:return k.goals
    if h==3:return tuple(p for p,t in zip(k.pots,ts)if t>20)
    if h==5:return tuple(p for p,t in zip(k.pots,ts)if t<=20)
    return (k.onions if max(ts)>20 else ())+ (k.plates if min(ts)<=20 and (max(ts)<=20 or v!=5)else ())

def clear(k,s,y,inside,h,v,ts):
    x=s//4
    goal=want(k,v,h,ts)
    options=[]
    neighbors,moves,_=lanes(k)
    for c in neighbors[x]:
        if c in (inside,y):continue
        spare=min((k.dist[p][4*c]for p in goal),default=0)
        options.append((spare+.8*len(neighbors[c]),c))
    if options:return moves.index(max(options)[1]-x)

def pressure(k,z,i,r,mode):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    for gate,inside,depth,dist,edges,faces in pockets(k):
        if x not in depth:continue
        dx=depth[x]
        dy=depth.get(y,-dist[y])
        if dy<0:
            if mode<2 or x!=gate or dist[y]>3:continue
            if r.last_hand<1:continue
            c=task(k,q,v,h,ts,it,(1,-1,True,False,10))
            if c not in faces or c not in want(k,h,v,ts):continue
            if k.dist[c][q]>=k.dist[c][s]+6:continue
            if r.still>=2 or r.dry>=11:continue
            return clear(k,s,y,inside,h,v,ts)
        if dx>dy:
            # The inner cook cannot pass the outer one. Take only jobs that
            # remain reachable on this side and otherwise keep moving out.
            need=want(k,h,v,ts)
            remain=[c for c in need if c in faces and faces[c]>dy]
            if remain:
                feasible=journeys(k,s,y)
                if any(c in feasible for c in remain):continue
            if mode==1 and r.clash==0 and r.dry<5 and dx>1:continue
            if h==1 and any(c in journeys(k,s,y)and w==9 for c,w in it):continue
            return edges[x]
        if dy>dx:
            if r.dry<3 and not r.clash:continue
            if mode==1 and r.dry<8 and r.clash<2:continue
            need=want(k,h,v,ts)
            if any(c in faces and faces[c]==dx and k.dist[c][s]<=2 for c in need):continue
            if dx:return edges[x]
            return clear(k,s,y,inside,h,v,ts)

def choose(e,o,old):
    k=e.k
    if area(k)<0 or not pockets(k):return old(e,o)
    if not hasattr(e,'pressure26'):e.pressure26=Member()
    r=e.pressure26;i=e.role;z=encode(k,o)
    r.learn(k,z,i)
    rclock=getattr(e,'rivers25',None)
    if rclock and rclock.active and r.dry<15:
        a=None
    else:a=pressure(k,z,i,r,MODE)
    return r.send(e,o,old,a)

