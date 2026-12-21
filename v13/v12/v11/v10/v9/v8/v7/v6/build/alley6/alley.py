"""Right-of-way for single-entry service aisles."""
from functools import lru_cache
MODE='wait'

@lru_cache(maxsize=128)
def lanes(k):
    if k.bridge:return ()
    delta=(-k.w,k.w,1,-1)
    edges={p:[p+t for t in delta if p+t in k.floor]for p in k.floor}
    if any(len(k.dist[o])!=len(k.moves) for o in k.onions+k.plates+k.pots+k.goals):return ()
    tails=[]
    for tip,n in sorted(edges.items()):
        if len(n)!=1: continue
        cells=[tip];c=n[0]
        while len(edges[c])==2:
            cells.append(c)
            c=next(p for p in edges[c] if p not in cells)
        if len(cells)<2 or len(edges[c])<3:continue
        cells.append(c)
        side=[p for p in edges[c] if p!=cells[-2]]
        tips=set(x+t for x in cells[:-1] for t in delta)-k.floor
        if not tips.intersection(k.pots+k.goals+k.plates+k.onions): continue
        tails.append((tuple(cells),tuple(side),tips))
    return tuple(tails)

@lru_cache(maxsize=4096)
def other_side(k,g,cells):
    starts=[s for s,d in k.dist[g].items() if d==1 and s//4 not in cells[:-1]]
    if not starts:return {}
    delta=(-k.w,k.w,1,-1)
    q=[s//4 for s in starts]
    policy={s//4:s%4 for s in starts}
    for u in q:
        for a,d in enumerate(delta):
            cell=u+d
            if cell in k.floor and cell not in policy:
                q.append(cell);policy[cell]=a^1
    return policy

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
    if old and old[i]//4==me and old[1-i]//4==them and old[2:4]==z[2:4]:
        actor.aisle_jam+=1
    else:actor.aisle_jam=0
    for cells,side,tips in policies:
        if MODE in ('bypass','react','short'):
            if k.onions[0] not in tips or len(k.onions)!=1:continue
            g=k.onions[0]; other=other_side(k,g,cells)
            if not other:continue
            if actor.aisle_jam>=2 and me in cells and them in cells:actor.aisle_bad=True
            if MODE=='react' and not getattr(actor,'aisle_bad',False):
                continue
            if MODE=='short' and (min(k.dist[g][x*4] for x in cells[:-1])>1 or k.plates[0] not in tips):continue
            if h==1 and max(z[4])>20 and not any(t==9 for _,t in z[5]) and (min(z[4])>20 or v==5 or k.plates[0] in tips):
                if min(z[4])<=20 and v!=5 and k.dist[k.plates[0]][s]+4<k.dist[k.plates[0]][q] and them not in cells and me in cells:continue
                if me in other:
                    a=other[me]
                    return 5 if me+delta[a]==g and a==s%4 else a
            if me not in cells or them not in cells or cells.index(me)<cells.index(them):continue
        if them in cells[:-1] and me in cells and cells.index(me)>cells.index(them):
            here=cells.index(me); there=cells.index(them)
            if (actor.aisle_jam>=1 or delta[q%4]==cells[there+1]-them or v in (3,5,9)):
                if here+1<len(cells):return delta.index(cells[here+1]-me)
                goals=k.pots if v in (3,5) else k.goals if v==9 else k.onions
                out=max(side,key=lambda p:min(k.dist[g][4*p] for g in goals))
                return delta.index(out-me)
        if MODE=='wait': continue
        if h==1 and (them in cells or me in cells or me in side):
            if max(z[4])>20 and k.onions[0] in tips and len(k.onions)==1 and (min(z[4])>20 or v==5 or k.plates[0] in tips):
                g=k.onions[0]; other=other_side(k,g,cells)
                if other and me in other:
                    a=other[me]
                    return 5 if me+delta[a]==g and a==s%4 else a
    return None

