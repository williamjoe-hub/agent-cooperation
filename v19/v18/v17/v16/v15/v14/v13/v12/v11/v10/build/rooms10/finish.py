"""Take the shortest nearly-complete recipe in the last cooking window."""
def finish(actor,z,r,mode):
    k,i=actor.k,actor.i
    s,o,h,g,ts=z[i],z[1-i],z[2+i],z[3-i],z[4]
    y,x=divmod(s//4,9);v,u=divmod(o//4,9)
    if actor.acc<14 or min(actor.scores)<.17*actor.acc or actor.stall10>=3:return None
    limit=53 if mode=='final' else 47
    if r>limit or h not in (1,3) or min(ts)<=20:return None
    onions=k.onions+tuple(c for c,v in z[5] if v==3)
    def evaluate(p,t):
        # Minimize time to finish a pot, including all of its missing onions.
        cost=k.dist[p][s] if h==3 else min(k.dist[c][s]+k.link[c,p] for c in onions)
        extra=max(0,t-21-(g==3))
        return cost+sum(sorted([k.link[c,p]+k.link[p,c] for c in onions]+[26]*2)[:extra])+25
    pred,p,t=min((evaluate(p,t),p,t) for p,t in zip(k.pots,ts))
    if mode=='sharp' and pred>r+2:return None
    if h==3:goal=p
    elif g==3 and t==21 and k.dist[p][o]<13:return None
    else:goal=min(onions,key=lambda c:k.dist[c][s]+k.link[c,p])
    a=k.first[goal][s]
    if a<4 and k.moves[s][a]//4==o//4:
        a=k.detour(s,o//4,goal)
        if a<0:return None
    return a
