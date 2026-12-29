"""Lock the aisle intervention only on a repeated, unproductive queue."""
from alley import lanes,other_side

def propose(actor,z):
    k,i=actor.k,actor.i
    policies=lanes(k)
    if not policies:return None
    s,q=z[i],z[1-i]
    me,them=s//4,q//4
    h,v=z[2+i],z[3-i]
    delta=(-k.w,k.w,1,-1)
    old=getattr(actor,'aisle_prev',None)
    actor.aisle_prev=z
    actor.aisle_jam=actor.aisle_jam+1 if old and old[i]//4==me and old[1-i]//4==them else 0
    actor.aisle_idle=actor.aisle_idle+1 if old and old[2:]==z[2:] else 0
    for cells,side,tips in policies:
        if len(k.onions)!=1 or k.onions[0] not in tips:continue
        g=k.onions[0]
        route=other_side(k,g,cells)
        if not route:continue
        if actor.aisle_jam>=5 and actor.aisle_idle>=25 and me in cells and them in cells:
            actor.aisle_lane=cells
        if getattr(actor,'aisle_lane',None)!=cells:continue
        if them in cells[:-1] and me in cells and cells.index(me)>cells.index(them):
            here=cells.index(me)
            if here+1<len(cells):return delta.index(cells[here+1]-me)
            out=max(side,key=lambda p:min(k.dist[o][4*p] for o in k.pots))
            return delta.index(out-me)
        if h==3 and v==1 and me in cells[:-1] and them in cells and actor.aisle_jam>=3 and min(z[4])<=16:
            # Give up a surplus ingredient and collect the plate from the dead end.
            dish=next((p for p in k.plates if k.dist[p][s]<=2),None)
            if dish is not None:
                empty=[a for a,b in enumerate(delta) if me+b in k.counters and me+b not in dict(z[5])]
                if empty:
                    actor.aisle_plate=dish
                    return 5 if s%4==empty[0] else empty[0]
        if getattr(actor,'aisle_plate',None) is not None:
            if h==1 and min(z[4])<=20:return k.first[actor.aisle_plate][s]
            actor.aisle_plate=None
        if h==1 and max(z[4])>20 and not any(t==9 for _,t in z[5]) and (min(z[4])>20 or v==5 or k.plates[0] in tips):
            if min(z[4])<=20 and v!=5 and k.dist[k.plates[0]][s]+4<k.dist[k.plates[0]][q] and them not in cells and me in cells:continue
            if me in route:
                a=route[me]
                return 5 if me+delta[a]==g and a==s%4 else a
    return None

