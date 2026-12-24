"""Reject excess ingredients until the next pot becomes available."""
def guard(k,z,i):
    s,h,u,v,ts,items=z[i],z[2+i],z[1-i],z[3-i],z[4],z[5]
    need=sum(max(0,t-20) for t in ts)
    if v==9 or need>3:return
    count=(v==3)+sum(t==3 and p in k.bridge for p,t in items)
    if count<need:return
    occupied=dict(items)
    plates=v==5 or any(t==5 and p in k.bridge for p,t in items)
    if h==3:
        if plates:return 4
        private=[p for p in k.counters if p not in k.bridge and p not in occupied and s in k.dist[p]]
        if private:return k.first[min(private,key=lambda p:k.dist[p][s])][s]
    if h==1:
        if not plates:
            target=min(k.plates,key=lambda p:k.dist[p][s])
            return k.first[target][s]
        if v==3 and need==0 and count>1:
            choices=[c for c,n in items if n==3 and c in k.bridge]
            if choices:return k.first[min(choices,key=lambda p:k.dist[p][s])][s]

def act(ep,z,remaining,action,mode='gap'):
    k,i=ep.k,ep.role
    if z[i] not in k.feed:return action
    if mode=='gap' and len(k.bridge)>3:return action
    if mode=='gate' and not ep.response.special:return action
    sug=guard(k,z,i)
    if sug is None:return action
    if mode=='freeze' and sug!=4:return action
    if mode=='stop' and z[2+i]!=3:return action
    if mode=='final' and max(z[4])>20:return action
    if mode=='urgent' and ((min(z[4])>0 or z[2+i]!=3) and not ep.response.special):return action
    if mode=='apply' and (z[2+i]!=3 or action!=5):return action
    return sug

