from functools import lru_cache
@lru_cache(128)
def gaps(k):
    if len(k.pots)!=2:return None
    stats=[3*min(k.link[o,p] for o in k.onions)+min(k.link[c,p] for c in k.plates)+min(k.link[p,x] for x in k.goals) for p in k.pots]
    if max(stats)-min(stats)<19:return None
    return stats.index(min(stats))

def route(a,z,rem,u,mode):
    k=a.k;i=a.i
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    D,L,F=k.dist,k.link,k.first
    near=gaps(k)
    if near is None:return None
    p=k.pots[near];b=k.pots[1-near]
    tim=ts[near];slow=ts[1-near]
    if slow<=20 or h==9:return None
    if a.generic.repeats>=3 and u<4:return None
    def toward(c):
        x=F[c][s]
        if x<4 and k.moves[s][x]//4==q//4:
            alt=k.detour(s,q//4,c)
            return None if alt<0 or D[c][k.moves[s][alt]]>D[c][s]+1 else alt
        return x
    if tim>20:
        if h==3 and (tim>21 or v!=3 or D[p][s]<=D[p][q]):
            if slow!=21 and D[p][s]<=D[b][s]+3:return toward(p)
        return None
    if mode==10:return None
    if h==1 and v!=5:
        plate=min(k.plates+tuple(c for c,x in it if x==5),key=lambda c:D[c][s]+L[c,p])
        eta=D[plate][s]+L[plate,p]
        if tim<=eta+(4 if mode==11 else 0) and (v!=1 or D[plate][s]<D[plate][q]):
            return toward(plate)
    if h!=3 or slow==21 or mode==11:return None
    if D[b][s]<=4 or D[p][s]+3>=D[b][s]:return None
    if v==5:
        if D[p][s]>=4:return toward(p)
        if u<4 and D[p][k.moves[s][u]]>D[p][s] and a.generic.wait<5:return 4
    if mode==13 and v!=5 and tim<=6:
        candidates=[c for c in k.counters if c not in dict(it) and D[c][s]<=3 and L[c,p]<=4]
        if candidates and not any(x==3 for c,x in it):
            return toward(min(candidates,key=lambda c:D[c][s]+.3*L[c,p]))
    return None
