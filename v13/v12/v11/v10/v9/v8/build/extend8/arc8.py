from functools import lru_cache
@lru_cache(128)
def ring(k):
    cells=[min(k.floor)]
    while len(cells)<len(k.floor):
        prev=cells[-2] if len(cells)>1 else -1
        c=cells[-1]
        candidates=[p for p in (c+1,c+k.w,c-1,c-k.w) if p in k.floor and p!=prev]
        cells.append(candidates[0])
    return {c:(cells[(j+1)%len(cells)],cells[j-1]) for j,c in enumerate(cells)}
def face(k,s,g):
    return k.first[g][s]
def act(actor,z,t,base,mode):
    if not mode or not actor.special:return base
    k=actor.k;i=actor.i;j=1-i;s=z[i];q=z[j];h=z[i+2];v=z[j+2];ts=z[4];items=z[5]
    if not k.ring or len(k.floor)<12:return base
    n=400-t
    if mode>=50:
        if h==9:
            goal=k.goals[0]
        elif mode in (52,53,54) and h==5 and min(ts)<=14:
            goal=k.pots[ts.index(min(ts))]
        elif mode==54 and h==3 and max(ts)>20:
            goal=min((p for p,u in zip(k.pots,ts) if u>20),key=lambda p:k.dist[p][s]+5*(ts[k.pots.index(p)]-21))
        else:return base
        if mode in (51,53) and actor.generic.wait<6:return base
        straight=k.first[goal][s]
        if straight==5:return base
        detour=k.detour(s,q//4,goal)
        if detour<0:return base
        return detour
    if mode>=30:
        prior=getattr(actor,'arc_prev',None)
        quiet=(h,v,ts,items)
        stalled=getattr(actor,'arc_stalled',0)+1 if prior==quiet else 0
        actor.arc_prev=quiet;actor.arc_stalled=stalled
        if stalled<(5,10,15)[mode%3]:return base
        s0,q0=s//4,q//4
        if mode in (30,31,32):
            if min(ts)!=0 or 5 in (h,v) or h not in (1,3):return base
            return act(actor,z,t,base,4 if h==3 else 11)
        if mode in (33,34,35):
            if v==9 or h==1 or v==5 and h!=9:return base
        if mode in (39,40,41) and (min(ts)!=0 or 5 in (h,v)):return base
        r=ring(k)
        if getattr(actor,'arc_start',None)!=n-stalled:
            actor.arc_start=n-stalled
            fwd,rev=r[s0]
            u=fwd
            steps=1
            while u!=q0 and steps<len(r):
                u=r[u][0];steps+=1
            actor.arc_start_dir=int(steps*2<=len(r))
        if (base==5 or k.moves[s][base]//4==s0 and base<4) and stalled%10<3:return base
        dest=r[s0][actor.arc_start_dir]
        if dest==q0:return base
        if stalled%14>=8:return base
        return (-k.w,k.w,1,-1).index(dest-s0)
    if mode<10:
        if h!=3 or max(ts)>20 or v==5:return base
        if mode in (1,3) and min(ts)>5:return base
        if mode in (1,2) and v==1 and min(k.dist[b][q] for b in k.plates)+1<min(k.dist[b][s] for b in k.plates):return base
        pick=(c for c in k.counters if c not in dict(items))
        c=min(pick,key=lambda c:k.dist[c][s]+.45*min(k.link[c,b] for b in k.plates))
        a=face(k,s,c)
        if k.moves[s][a]//4!=q//4:return a
        return base
    if mode in (10,11,12):
        if v==5:return base
        if not min(ts)<=20:return base
        rush= min(ts)<=(5 if mode==10 else 14 if mode==11 else 20)
        if not rush:return base
        if h==1 and v!=5:
            p=min(k.plates,key=lambda b:k.dist[b][s])
            if v!=1 or k.dist[p][s]<=k.dist[p][q]:
                if k.moves[s][face(k,s,p)]//4!=q//4:return face(k,s,p)
        elif h==3 and max(ts)<=20:
            return act(actor,z,t,base,4)
        return base
    if mode>=20:
        if min(ts)<=20 and v!=5 and h==3 and max(ts)<=20:return act(actor,z,t,base,4)
        nxt,prev=ring(k)[s//4]
        if h==5 or h==9 or h==1 and min(ts)<=20 and v!=5:return base
        if base==5 or base==4 or k.moves[s][base]//4==s//4:return base
        if mode in (21,22) and actor.generic.wait<5:return base
        if mode==22 and (q//4!=k.moves[s][base]//4):return base
        if nxt==q//4:return base
        return (-k.w,k.w,1,-1).index(nxt-s//4)
    return base
