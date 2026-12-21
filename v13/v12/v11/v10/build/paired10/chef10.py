"""Proactive plate pickup and pot choice in two-pot, split kitchens."""
from functools import lru_cache
@lru_cache(256)
def cost(k):
    return {p:3*min(k.link[c,p]+.45*k.link[o,c] for c in k.bridge for o in k.onions)+min(k.link[c,p]+.4*k.link[b,c] for c in k.bridge for b in k.plates)+k.link[p,k.goals[0]] for p in k.pots}
def choose(ep,z,rem,mode):
    k=ep.k;i=ep.role
    if not ep.response.unseen or not k.bridge or len(k.pots)!=2 or z[i] in k.feed:return None
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    D,L,F=k.dist,k.link,k.first
    active=[(p,t) for p,t in zip(k.pots,ts) if t<=20]
    need=[(p,t) for p,t in zip(k.pots,ts) if t>20]
    pscore=cost(k)
    held=[(c,x) for c,x in it if s in D[c]]
    plates=[c for c,x in held if x==5]
    onions=[c for c,x in held if x==3]
    if mode>=5:
        from rescue10 import repair
        return repair(ep,z,rem,mode)
    if h==1 and plates and active and mode!=2:
        p,t=min(active,key=lambda x:x[1])
        c=min(plates,key=lambda c:D[c][s]+L[c,p])
        if t<=D[c][s]+L[c,p]+(0 if mode==1 else 4) or not onions:return F[c][s]
    if mode==1:return None
    if h==3 and need:
        p,t=min(need,key=lambda pt:(pt[1],D[pt[0]][s]+.42*pscore[pt[0]]))
        return F[p][s]
    if mode<4:return None
    if h==9:return F[min(k.goals,key=lambda c:D[c][s])][s]
    if h==5 and active:
        p,t=min(active,key=lambda pt:max(pt[1],D[pt[0]][s])+.3*L[pt[0],k.goals[0]])
        return 4 if t>0 and F[p][s]==5 else F[p][s]
    if h==1 and onions and need:
        p,t=min(need,key=lambda pt:(pt[1],pscore[pt[0]]))
        return F[min(onions,key=lambda c:D[c][s]+L[c,p])][s]
    return None
