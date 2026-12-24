from functools import lru_cache
from cross import transfer
@lru_cache(200)
def cuts(k):
    out=[]
    for c in k.counters:
        sides=[c+d for d in (-k.w,k.w,1,-1) if c+d in k.floor]
        if len(sides)>=2:out.append(c)
    return out

def propose(a,z,rem,u,mode):
    k=a.k;i=a.i
    if k.ring or k.bridge or not cuts(k) or rem<26:return None
    if mode>=14:
        from adapt10 import call
        return call(a,z,rem,u,mode)
    if mode>=4:
        from more10 import alternate
        return alternate(a,z,rem,u,mode)
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    need=[p for p,t in zip(k.pots,ts) if t>20]
    if not need:return None
    if h==3:
        if v not in (1,3) or (v==3 and mode==1) or any(x==3 for c,x in it):return None
        choices=[]
        for c in cuts(k):
            if c in dict(it):continue
            for p in need:
                direct=min(d[g][s] for g in need)
                cost=d[c][s]+L[c,p]
                if direct-cost<1 and mode<3:continue
                if d[c][q]>d[c][s]+(3 if mode==1 else 7):continue
                if d[p][q]>d[p][s]-2:continue
                if d[c][q]+L[c,p]>direct+3:continue
                choices.append((cost+.55*d[c][q],c))
        if choices:return F[min(choices)[1]][s]
    if h==1 and mode>=2:
        if any(x==3 for c,x in it):
            cand=[(d[c][s]+min(L[c,p] for p in need),c) for c,x in it if x==3]
            if min(cand)[0]+1<min(d[o][s]+L[o,p] for o in k.onions for p in need):return F[min(cand)[1]][s]
    return None
