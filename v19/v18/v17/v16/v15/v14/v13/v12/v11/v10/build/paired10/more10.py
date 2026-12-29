"""Offer a short transfer, then commit to a different job until the item is taken."""
from pass10 import cuts
from cross import predict
from functools import lru_cache

@lru_cache(32768)
def choose(k,s,q,h,v,ts,items,mode):
    D,L,F=k.dist,k.link,k.first
    target=[c for c,t in zip(k.pots,ts) if (h==3)==(t>20)] if h!=9 else k.goals
    if not target or any(x==h for c,x in items):return None
    shortest=min(D[p][s] for p in target)
    if shortest<5:return None
    out=[]
    for c in cuts(k):
        us=D[c][s]
        other=D[c][q]
        if us>5 or c in dict(items):continue
        if v!=1 and h!=3:continue
        if other>max(us+4,6):continue
        if D[c][q]>min(D[o][q] for o in (k.onions if h==3 else k.plates)) and h!=9:continue
        for p in target:
            if D[p][q]+2>D[p][s]:continue
            gain=shortest-us-L[c,p]
            if gain<2:continue
            # A receiver needs to approach from a different face.
            if us+other>=shortest+3:continue
            score=max(other,us)+L[c,p]+.35*us
            if score<shortest+1:out.append((score,c))
    return min(out)[1] if out else None

def alternate(a,z,rem,u,mode):
    if mode>=8:
        from alley10 import guard
        return guard(a,z,rem,u,mode)
    k=a.k;i=a.i
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    D,L,F=k.dist,k.link,k.first
    if getattr(a,'halt10',False):return None
    if getattr(a,'sent10',None):
        c,item,ttl=a.sent10
        if c not in dict(it):
            if h==item:a.halt10=True
            a.sent10=None
        elif rem<ttl:
            a.halt10=True
            return None
        elif h==1:
            if item!=3 or max(ts)>21 or sum(max(0,t-20) for t in ts)>1:
                options=k.onions
            elif min(ts)<=20:options=k.plates
            else:return 4
            dest=min(options,key=lambda c:D[c][s])
            return F[dest][s]
        else:return None
    if mode==4 and h!=3:return None
    if mode==5 and h!=9:return None
    if mode==6 and h==3:return None
    if h not in (3,5,9) or v!=1:return None
    if h==3 and min(ts)<=20:return None
    c=choose(k,s,q,h,v,ts,it,mode)
    if c is None:return None
    move=F[c][s]
    if move==5:a.sent10=(c,h,rem-9)
    return move
