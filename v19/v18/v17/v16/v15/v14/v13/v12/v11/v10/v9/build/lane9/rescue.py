"""Break prolonged handoff stalls while leaving normal interactions unchanged."""

def action(ep,z,r,mode):
    k=ep.k;i=ep.role
    if len(k.bridge)<4:return None
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occ=dict(it);t=400-r
    prev=getattr(ep,'watched',None)
    if prev is None:
        ep.changed=t;ep.success={};ep.outcome={};ep.tries=0;ep.stuck=0
    elif v!=prev[3-i]:
        ep.changed=t;ep.tries=0
        if v in (3,5) and prev[3-i]==1:
            for c,x in prev[5]:
                if c not in occ and x==v and c in k.bridge:
                    ep.success[v,c]=min(5,ep.success.get((v,c),0)+1)
    ep.watched=z
    wait=t-ep.changed
    if s not in k.feed:
        if h==3 and v==1 and not it and min(ts)>20 and max(ts)!=min(ts):
            return F[k.pots[ts.index(min(ts))]][s]
        return None
    limit=(13 if mode in (20,21,22) else 23)
    if wait<limit:return None
    free=[b for b in k.bridge if b not in occ]
    occupied=[b for b in k.bridge if b in occ]
    def nearest(G):
        if G:return F[min(G,key=lambda c:d[c][s])][s]
        return 4
    def stash():
        g=[c for c in k.counters if c not in occ and s in d[c] and c not in k.bridge]
        return nearest(g or free)
    if v==1:
        need=5 if min(ts)<=3 else 3
        # alternate among nearest, preferred, and new slots after a failed exchange
        phase=(wait-limit)//13
        front=sorted(k.bridge,key=lambda b:(d[b][q]+.25*k.relay[b]-.6*ep.success.get((need,b),0),b))
        best=front[phase%len(front)]
        if mode in (21,24):best=k.bridge[phase%len(k.bridge)] if phase else front[0]
        if occ.get(best)!=need:
            if h==1:
                if best in occ:return F[best][s]
                cand=[c for c,a in it if a==need and s in d[c]]
                return nearest(cand or (k.plates if need==5 else k.onions))
            if h==need and best not in occ:return F[best][s]
            return stash()
        if h==1:
            extra=[c for c in occupied if occ[c]!=need]
            if extra:return nearest(extra)
        elif h!=need:return stash()
        return 4
    if mode in (20,23) or v==5 and min(ts)>0:return None
    # change queue visibility and our inventory to induce a different response.
    phase=(wait-limit)//15
    if mode in (21,24) and phase%2==0:
        if h==1:return nearest(occupied)
        return stash()
    if phase%3==0:
        wanted=3
    elif phase%3==1:
        wanted=5
    else:
        wanted=1
    if h==wanted:
        return 4
    if h==1:
        same=[c for c in occupied if occ[c]==wanted]
        return nearest(same or (k.plates if wanted==5 else k.onions))
    if free:
        return F[min(free,key=lambda c:d[c][s]+d[c][q])][s]
    return stash()

