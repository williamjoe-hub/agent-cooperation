"""Estimate available time before the next soup and control stock accordingly."""
from relay8 import costs

def pace(k,z,i,rem,args):
    init,lag,top,cost,guard=args
    s,u,h,v,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occupied=dict(items)
    free=[b for b in k.bridge if b not in occupied]
    if not free:return 4
    dishes=sum(a==5 for b,a in items)+(v==5)
    onions=sum(a==3 for b,a in items)+(v==3)
    vacant=sum(max(t-20,0) for t in ts)
    busy=sum(t<=20 for t in ts)
    left=vacant-onions
    # Three onions per plate, counting both pending and consumed inventory.
    spare=6-left-3*dishes
    if h==1:
        plate=(spare>=init or (busy and not dishes and (min(ts)<=lag or rem<33)))
        targets=k.plates if plate else k.onions
        goal=min(targets,key=lambda p:d[p][s]+top*min(L[p,b]+k.relay[b] for b in free))
        return F[goal][s]
    if h==3:
        if onions>=guard or (left<=0 and guard<=3 and not v==9):return 4
        candidates=[(p,t) for p,t in zip(k.pots,ts) if t>20]
    else:
        if not busy and rem>=28:return 4
        candidates=[(p,t) for p,t in zip(k.pots,ts) if t<=20]
    c=costs(k)
    def value(b):
        rank=min((L[b,p]+.25*c[p]+(3*(t-21) if h==3 else .4*t) for p,t in candidates),default=k.relay[b])
        eta=d[b][s]
        return eta+rank*cost
    goal=min(free,key=value)
    return F[goal][s]

