"""Recover sole-pot access by staging an object and changing approach side."""
from functools import lru_cache
from robust import journeys
from decide24 import commit

@lru_cache(24)
def geometry(k):
    if len(k.pots)!=1:return
    p=k.pots[0]
    approaches=tuple(v//4 for v in k.moves if v//4+(-k.w,k.w,1,-1)[v%4]==p)
    if len(approaches)!=1:return
    sq=approaches[0]
    offsets=(-k.w,k.w,1,-1)
    opposite=sq+(sq-p)*2
    if opposite not in k.counters:return
    sides=[sq-1,sq+1,sq+(sq-p)]
    if any(x not in k.floor for x in sides):return
    usable=tuple(c for c in k.counters if any(c+d in k.floor for d in offsets))
    return sq,opposite,tuple(sides),usable

def path(k,s,targets,block):
    j=journeys(k,s,block)
    return min(((len(route),route[0],c)for c in targets for _,route in j.get(c,())),default=(90,None,0))

def approach(k,s,targets,block):
    a=path(k,s,targets,block)[1]
    return a if a is not None else path(k,s,targets,-1)[1]

@lru_cache(2048)
def towards(k,s,cell,forbidden):
    if s//4==cell:return 4
    queue=[(s,None)]
    seen={s//4}
    for a,u in queue:
        for b,x in enumerate(k.moves[a][:4]):
            n=x//4
            if n==forbidden or n in seen:continue
            c=b if u is None else u
            if n==cell:return c
            queue.append((x,c));seen.add(n)

def react(e,w,variant=0):
    k=e.k;i=e.role;j=i^1
    info=geometry(k)
    if info is None:return
    sq,park,sides,counters=info
    z=e.sense24.previous
    s,q,h,g=z[i],z[j],z[2+i],z[2+j]
    left=z[4][0]
    if not hasattr(w,'jam'):
        w.jam=w.opens=w.stand=w.fast=w.since=0
        w.hold=w.last=None
    same=w.hold==(g,max(left,20))
    w.hold=g,max(left,20)
    w.jam=(1+w.jam if same else 1)if q//4==sq else 0
    w.opens=max(0,w.opens-1)
    if h==9 or g==9:
        w.jam=w.opens=0
        return
    items=dict(z[5])
    dishes=tuple(c for c,u in z[5]if u==5)
    onions=tuple(c for c,u in z[5]if u==3)
    spare=tuple(c for c in counters if c not in items)
    ready=left<=20
    def visit(places):return approach(k,s,places,q//4)
    def clear():
        if ready:
            if g==5:return
            if h==5:
                a=visit(k.pots)
                return 4 if a==5 and left else a
            if h==1:return visit(k.plates+dishes)
            if h==3 and spare:return visit(spare)
        else:
            if h==3:return visit(k.pots)
            if h==1:return visit(k.onions+onions)
            if h==5 and spare:return visit(spare)
    if q//4!=sq:
        if w.opens and (q//4 not in sides or h in (5,3) or w.opens>=6):
            return clear()
        return
    if g==5 and ready and left>0:return
    if ready and g==3:delay=(3,5,3,4,6,5)[variant]
    elif not ready and g==3:delay=7
    elif ready and g==5:delay=11
    else:delay=9
    n=w.jam-delay
    if n<0:return
    w.opens=10
    if variant in (1,3) and n<9 and h==5 and ready:
        target=sides[(n//4)%2]
        return towards(k,s,target,sq)
    if variant in (1,3):n=max(0,n-9)
    epoch=n%40
    if park not in items and epoch<24 and spare:
        if h!=1:
            return visit((park,))
        if not ready:return visit(k.onions+onions)
        return visit((k.plates+dishes if variant not in (2,3) else k.onions+onions))
    targets=sides
    if variant>=4:
        targets=(sides[1],sides[0],sides[2])
    if epoch<23:
        if h==1 and epoch>=(8 if variant not in (4,5) else 4):
            return visit(k.plates+dishes if ready else k.onions+onions)
        a=towards(k,s,targets[(epoch//6)%3],sq)
        if a==4 and epoch%3==0:
            return (0 if s//4==sides[2] else 3 if s//4==sides[0] else 2)
        return a
    if epoch<31:
        if h!=1 and spare:return visit(spare)
        if park in items:return visit((park,))
    if h==1:return visit((k.plates+dishes if ready else k.onions+onions))
    return towards(k,s,targets[1 if epoch<36 else 0],sq)

def select(e,w,family=0):
    a=react(e,w,family)
    if a is not None:return commit(e,a)

