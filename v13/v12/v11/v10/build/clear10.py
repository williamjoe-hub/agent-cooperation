"""Handoff variants tested in isolation on generated kitchens."""
def choose(a,z,h,action,mode):
    k,i=a.k,a.i
    if not k.bridge or not a.unseen or z[i] not in k.feed:return action
    mate=z[3-i]
    s=z[i];hand=z[i+2]
    ready=min(z[4])
    stalled=ready==0 and mate==3
    a.held10=getattr(a,'held10',0)+1 if stalled else 0
    if a.held10>=16:a.jam10=True
    stuck=getattr(a,'jam10',False)
    if mode in (1,2,3) and a.held10<16:return action
    if mode in (4,5) and not stuck:return action
    if mode in (4,6,8) and ready>20:return action
    if mode in (5,7) and ready>10:return action
    d=k.dist;stock=dict(z[5])
    def walk(targets):
        best=min((p for p in targets if s in d[p]),key=lambda p:d[p][s],default=None)
        return 4 if best is None else k.first[best][s]
    onions=[p for p in k.bridge if stock.get(p)==3]
    plates=[p for p in k.bridge if stock.get(p)==5]
    if mode in (2,3) and (plates or hand==5):
        return walk(plates) if hand==1 else 4
    if hand==3 and mode!=2:
        return walk([p for p in k.counters if p not in k.bridge and p not in stock])
    if hand==1 and onions and mode!=2:
        return walk(onions)
    if mode==8 and mate==3:
        return walk(plates) if hand==1 else 4
    if hand==1 and (plates or mate in (5,9)):
        return action if a.held10>=16 and mode!=1 else 4
    if hand==1 and mate not in (5,9):return walk(k.plates)
    return action

