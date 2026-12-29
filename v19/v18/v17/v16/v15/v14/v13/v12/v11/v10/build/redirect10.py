"""Test moving the plate toward an unfinished pot if the cook has held an onion for too long."""
def choose(a,z,h,action,m):
    k,i=a.k,a.i
    if not k.bridge or not a.unseen or z[i] not in k.feed:return action
    mate=z[3-i]
    s=z[i];hand=z[i+2]; q=z[1-i]
    d=k.dist;stock=dict(z[5])
    def walk(targets):
        best=min((p for p in targets if s in d[p]),key=lambda p:d[p][s],default=None)
        return 4 if best is None else k.first[best][s]
    stalled=min(z[4])==0 and mate==3
    a.jam_ticks=getattr(a,'jam_ticks',0)+1 if stalled else 0
    if a.jam_ticks<(16 if m<14 else 31):return action
    dt=a.jam_ticks-(16 if m<14 else 31)
    pots=[p for p,t in zip(k.pots,z[4]) if t>20]
    if not pots:pots=list(k.pots)
    target=min(pots,key=lambda p:d[p].get(q,1000))
    plates=[b for b in k.bridge if stock.get(b)==5]
    onions=[b for b in k.bridge if stock.get(b)==3]
    if m in (11,12,15) and (dt//36)%2==1:
        return walk(plates) if hand==1 else 4
    if hand==3:
        return walk([p for p in k.counters if p not in k.bridge and p not in stock])
    best=min(k.bridge,key=lambda b:k.link[b,target])
    if m in (13,16) and (dt//32)%2==1:best=max(k.bridge,key=lambda b:k.link[b,target])
    if hand==1:
        if onions and (m in (10,12,14) or best in onions):return walk(onions)
        if best in plates:return 4
        if plates:return walk(plates)
        return walk(k.plates)
    if hand==5:
        free=[b for b in k.bridge if b not in stock]
        if not free:return 4
        return walk([min(free,key=lambda b:k.link[b,target])]) if best in stock else walk([best])
    return action

