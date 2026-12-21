"""Pace variants conditional on estimated time to cook the next batch."""
from lane9 import price
def action(ep,z,r,mode):
    k=ep.k;i=ep.role
    if z[i] not in k.feed or len(k.bridge)<4:return None
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occ=dict(it);t=400-r
    free=[b for b in k.bridge if b not in occ]
    count=sum(x==3 and q in d[c] for c,x in it)+(v==3)
    dishes=sum(x==5 and q in d[c] for c,x in it)+(v==5)
    left=sum(max(u-20,0) for u in ts)-count
    ready=6-left-3*dishes
    active=min(ts)<=20
    costs=price(k)
    jobs=[(p,u) for p,u in zip(k.pots,ts) if (u>20)==(h==3)]
    if h==1:
        earliest=min(ts)
        target=min(k.pots,key=lambda p:costs[p]+5*(ts[k.pots.index(p)]-21) if ts[k.pots.index(p)]>20 else costs[p]+30)
        eta=d[k.plates[0]][s]+min(L[k.plates[0],b]+L[b,target] for b in k.bridge)
        # The fifth onion may be early enough if the cooking window permits it.
        due=ready>=5 or active and dishes==0 and (earliest<=eta-3 or t>366 or left<=0)
        if mode in (32,35):due=ready>=4 or active and dishes==0 and (earliest==0 or t>365)
        if mode in (31,34):due=ready>=5 or active and dishes==0 and (earliest==0 or t>365)
        g=min(k.plates if due else k.onions,key=lambda c:d[c][s])
        a=F[g][s]
        if a==5 and not due and (left<=0 or count>=2):return 4
        return a
    if not free:return 4
    if h==3 and left<=0 and v!=9:return 4
    if h==5 and not active and t<375:return 4
    def score(b):
        rel=min((L[b,p]+.25*costs[p]+(5*(u-21) if h==3 else .25*u) for p,u in jobs),default=k.relay[b])
        if mode in (33,34,35):
            pref=min((max(d[b][s]*.75,L[b,p])+.75*(d[b][s]+L[b,p])+.35*costs[p]+(6*(u-21) if h==3 else .4*u) for p,u in jobs),default=d[b][s]+k.relay[b])
            return pref+.4*d[b][q]*(v==1)
        return d[b][s]+1.2*rel+(.5 if v==1 else 0)*d[b][q]
    return F[min(free,key=score)][s]

