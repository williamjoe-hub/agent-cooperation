"""Test delivery protection: a cook should take a plate when soup is ready."""
def action(ep,z,r,mode):
    k=ep.k;i=ep.role
    if len(k.bridge)<4 or z[i] not in k.feed:return None
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occ=dict(it);t=400-r
    prev=getattr(ep,'view9',None)
    if prev is None or v!=prev[3-i]:ep.changed9=t;ep.hesitate9=False
    ep.view9=z
    wait=t-ep.changed9
    if v==3 and wait>=13:ep.hesitate9=True
    if mode in (52,53) and not ep.hesitate9 and not ep.response.special:return None
    free=[b for b in k.bridge if b not in occ]
    onions=[b for b in k.bridge if occ.get(b)==3]
    plates=[b for b in k.bridge if occ.get(b)==5]
    def near(G):return F[min(G,key=lambda g:d[g][s])][s] if G else 4
    def stash():return near([g for g in k.counters if s in d[g] and g not in occ and g not in k.bridge])
    if min(ts)> (5 if mode in (51,53) else 1):return None
    if v not in (1,3):return None
    if v==3 and wait<11 and mode not in (51,53):return None
    if not plates:
        if h==5:
            if not free:return 4
            p=k.pots[ts.index(min(ts))]
            b=min(free,key=lambda b:d[b][s]+.8*d[b][q]+.8*L[b,p])
            return F[b][s]
        if h==1:return near(k.plates)
        return stash()
    if v==3 and wait>=17:
        if wait%26<13:
            if h==1:return near(onions) if onions else 4
            return stash()
        if h==1:return near(k.plates)
        return 4
    if not onions and wait<13:return 4
    if h==3 and not onions:return 4
    if h==3:return stash()
    if h==1:
        if onions:return near(onions)
        if wait>13 and min(d[b][q] for b in plates)>1:return near(plates)
    if h==5 and free:return F[min(free,key=lambda b:d[b][q])][s]
    return 4

