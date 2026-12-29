"""Single-stove coordination. Leave a dish where it can be recovered after a queue clears."""
from functools import lru_cache
from robust import journeys
from decide24 import commit

@lru_cache(16)
def setup(k):
    cap=k.pots[0]
    air=tuple(v//4 for v in k.moves if v//4+(-k.w,k.w,1,-1)[v%4]==cap)
    if len(air)!=1:return None
    square=air[0]
    # Reserve shelf space next to a plate dispenser to allow either cook to take the next trip.
    homes=tuple(c for c in k.floor if any(c+d in k.plates for d in (-k.w,k.w,1,-1)))
    slots=tuple(c for c in k.counters if any(h+d==c for h in homes for d in (-k.w,k.w,1,-1)))
    return square,homes,slots

def path(k,s,items,targets,block=-1):
    table=journeys(k,s,block)
    return min(((len(p),p[0],c)for c in targets for _,p in table.get(c,())),default=(99,None,None))

def approach(k,s,tasks,other):
    p=path(k,s,None,tasks,other)
    if p[1] is None:return path(k,s,None,tasks)[1]
    return p[1]

def respond(e,w,family=0):
    k=e.k;i=e.role;j=1-i
    if len(k.pots)!=1:return
    z=e.sense24.previous
    s,q,h,g=z[i],z[j],z[2+i],z[2+j]
    left=z[4][0];items=dict(z[5])
    if not hasattr(w,'locked'):
        w.locked=w.opened=w.wait_clear=w.seated=0
        w.preserve=None
    data=setup(k)
    if not data:return
    cell,homes,slots=data
    held=left<=20 and q//4==cell and g==3
    w.locked=w.locked+1 if held else 0
    w.opened=max(0,w.opened-1)
    if h==9 or left>20:
        w.opened=0
        w.preserve=None
        return
    if not held:
        if not w.opened or g in (5,9):return
        if h==5:
            a=approach(k,s,k.pots,q//4)
            return 4 if a==5 and left>0 else a
        if h==1:return approach(k,s,k.plates+tuple(c for c,o in z[5] if o==5),q//4)
        return
    if w.locked < (6 if family==1 else 3):return
    w.opened=10
    n=w.locked
    if family==1:n-=3
    # If the blocked cook cannot work, switch jobs by placing the dish within reach.
    if n%31<3 and h==5 and n>20:return 4
    stock=tuple(c for c in slots if c in items)
    free=tuple(c for c in slots if c not in items)
    if h in (3,5):
        tasks=free if h==5 or not free else tuple(c for c in k.counters if c not in items and c not in slots)
        if not tasks:tasks=tuple(c for c in k.counters if c not in items)
        _,a,c=path(k,s,items,tasks,cell)
        if a==5:
            w.preserve=c;w.wait_clear=6 if family!=2 else 2
        return a
    if h==1:
        if w.wait_clear>0:
            w.wait_clear-=1
            return 4
        food=tuple(c for c,v in z[5]if v==3 and c not in slots)
        if n>=15 and n%31>=16 and food:
            return approach(k,s,food,cell)
        plates=tuple(c for c,v in z[5]if v==5)
        return approach(k,s,plates or k.plates,cell)

def select(e,w,family=0):
    u=respond(e,w,family)
    if u is not None:return commit(e,u)

