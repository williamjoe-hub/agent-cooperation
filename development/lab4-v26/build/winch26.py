"""Repair an observable failed exchange without changing the other routine."""
from option25 import paths
from track25 import override
def action(k,z,i,t,w,a,version):
    s=z[i];q=z[i^1];h=z[i+2];g=z[3-i]
    source=s in k.feed
    # Never change a cooperative turn if there is no observed disagreement.
    if w.strong(6)or t<9:return
    rack=k.bridge
    stock=dict(z[5]);ts=z[4];lo=min(ts);hi=max(ts)
    p=paths(k,s);r=paths(k,q);d=(-k.w,k.w,1,-1)
    front=s//4+d[s%4];face=q//4+d[q%4]
    onions=[c for c in rack if stock.get(c)==3]
    plates=[c for c in rack if stock.get(c)==5]
    free=[c for c in rack if c not in stock]
    open_pots=sum(max(0,t-20)for t in ts)
    slow=min(w.still,w.nochange)
    param=version%10
    quick=param==2
    def first(cells):
        return p[min(cells,key=lambda c:p[c].d)].first if cells else None
    def put_aside(avoid):
        quiet=[c for c in k.counters if c not in rack and c not in stock and c in p]
        candidates=[c for c in free if c!=avoid]
        if h==3 and (open_pots<=len(onions)+(g==3) or lo==0 and onions):
            if quiet:return first(quiet)
        if not candidates:return first(quiet)
        return first(candidates)
    if source:
        if param>=1 and h==3 and a==5 and front in rack and front not in stock and (g!=5 or not quick):
            # Do not give a seventh onion when both burners are occupied.
            if len(onions)+(g==3)>=open_pots and lo>=1 and max(ts)<=22:
                if not plates and g!=5 and lo<=20:
                    return put_aside(front)
                return 4
            if quick and g==1 and lo==0 and plates and len(onions)>=1 and w.dry>8:return 4
        if w.dry<(7 if quick else 10) or slow<(3 if quick else 5):return
        if g==1:
            need_bowl=lo<=5 or lo<=11 and (hi<=20 or bool(onions))
            want=5 if need_bowl else 3 if hi>20 else 5
            if face in rack:slot=face
            elif slow>=10:slot=min(rack,key=lambda c:r[c].d)
            else:return
            if stock.get(slot)==want:
                if slow<16 or slot==face:return
                return first([slot]) if h==1 else put_aside(slot)
            if h==1:
                if slot in stock:return p[slot].first
                candidates=(list(k.plates)+plates if want==5 else list(k.onions)+onions)
                return first(candidates)
            if h==want and slot not in stock:return p[slot].first
            return put_aside(slot)
        if g==5 and lo>20 and not onions and hi>20 and slow>=9:
            if h==1:return first(k.onions)
            slot=min(free,key=lambda c:r[c].d) if free else None
            if slot is not None and h==3:return first([slot])
            return put_aside(slot)
        if (g==3 and lo<=1 or g==5 and lo>20)and slow>=14:
            slot=min(rack,key=lambda c:r[c].d)
            if slot in stock and h==1:return first([slot])
            if h==1 and g==3:return first(plates or k.plates)
            if h==1 and g==5:return first(onions or k.onions)
            choice=[c for c in free if c!=slot]
            if slow%17<8 and choice:return first(choice)
            if w.dry>=38:return put_aside(slot)
    elif w.dry>=(15 if quick else 21)and w.nochange>=12 and h!=9:
        if h==3 and hi>20 or h==5 and lo<=20:return
        if h==1:
            if hi>20 and onions or lo<=20 and plates:return
            if g==5 and lo>20 and plates and slow>=12:return first(plates)
            if g==3 and hi<=20 and onions and slow>=12:return first(onions)
            if face in rack and face in stock and slow>=5:return first([face])
            if slow>=12 and g!=1 and (plates or onions):
                return first(plates+onions)
        if h==5 and lo>20 or h==3 and hi<=20:
            if slow>8 and w.dry%15<7:return 4
            private=[c for c in k.counters if c not in rack and c not in stock and c in p]
            if private and slow>=14:return first(private)
            return first([c for c in free if c!=face])
def tune(e,o,a,version):
    if e.active or not e.k.bridge or not hasattr(e,'track25'):return a
    w=e.track25;z=w.old
    v=action(e.k,z,e.role,o['step'],w,a,version)
    if v is None or v==a:return a
    e.hits26=getattr(e,'hits26',0)+1
    for field in ('bay26','score25'):
        if hasattr(e,field):getattr(e,field).pick=-1
    return w.sent(e,override(e,v),9)
def trial(e,o,old,version,more):
    return tune(e,o,old(e,o),version)
