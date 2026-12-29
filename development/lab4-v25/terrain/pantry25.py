"""Keep shared spaces free for ingredients and route offers toward the working burner."""
from functools import lru_cache
from dynamics import encode
from cart25 import Clerk,apply,choose_target
MODE=0

@lru_cache(32)
def stash(k):
    return tuple(c for c in k.counters if c not in k.bridge and any(s not in k.feed for s in k.dist[c]))

def rescue(k,z,i,r,h,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L=k.dist,k.link
    if min(ts)<=20 or u==9 or h<23:return
    tab=dict(it)
    plates=[c for c in k.bridge if tab.get(c)==5]
    veg=[c for c in k.bridge if tab.get(c)==3]
    private=[c for c in stash(k)if c not in tab]
    spare=[c for c in k.bridge if c not in tab]
    if u==3:return
    constrained=v==5 and r.peer_hand>=3 and plates
    if not constrained and not r.suspect:return
    if not plates and u!=5:return
    if veg and u==1:return
    if u==5:
        if not veg and v==1 and mode in (0,2,3,5):
            return 4
        if v==3 and not veg and r.peer_hand<=4 and mode in (0,2,3):return 4
        options=private
        if not options:
            options=sorted(spare,key=lambda c:-d[c][q])
            if not options:return
            return k.first[options[0]][s]
        target=min(veg,key=lambda c:d[c][s])if veg else min(k.bridge,key=lambda c:d[c][q])
        store=min(options,key=lambda c:d[c][s]+.68*L[c,target])
        return k.first[store][s]
    if v==5 and plates or r.suspect and r.dry>10 and plates and v==1:
        target=min(plates,key=lambda c:d[c][q]+.32*d[c][s])
        return k.first[target][s]

def offer(k,z,i,r,h,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if mode==0:return apply(k,z,i,r,h,1)
    first=not it and ts==(23,23) and not r.npot and v==1 and u==3
    if first:
        if mode in (1,3,5):return
        if mode==2:
            near=min(k.bridge,key=lambda c:k.dist[c][s])
            if k.relay[near]<5:return
        return apply(k,z,i,r,h,1)
    if not r.suspect or h<=28:return
    if r.t<=17 and min(r.fail)<=2 and mode in (2,3):return
    if u in (3,5):
        if mode in (4,5)and not r.faults:return
        if r.task not in k.bridge or r.task in dict(it):
            r.task=choose_target(k,z,i,r,1)
        if r.task is not None:return k.first[r.task][s]
    if r.peer_hand>=11 and v==3 and u==1 and max(ts)>20 and mode in (1,2,3):
        return k.first[k.onions[0]][s]

def choose(e,o,old):
    k=e.k;i=e.role
    if not k.bridge:return old(e,o)
    z=encode(k,o)
    if not hasattr(e,'pantry25'):e.pantry25=Clerk()
    r=e.pantry25
    r.record(k,z,i)
    func=offer if z[i]in k.feed else rescue
    a=func(k,z,i,r,o['remaining'],MODE)
    return r.send(e,o,old,a)
