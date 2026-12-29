"""Balance work on the two sides of a shared counter under an unknown cook."""
from dynamics import encode
from switch14 import Match


def supply(k, z, i, h):
    s, q, x, y = z[i], z[1-i], z[2+i], z[3-i]
    t, it = z[4], dict(z[5])
    hot = [(p, u) for p, u in zip(k.pots,t) if u<=20]
    raw = [(p, u) for p, u in zip(k.pots,t) if u>20]
    plates = (y==5) + sum(it.get(c)==5 for c in k.bridge)
    onions = (y==3) + sum(it.get(c)==3 for c in k.bridge)
    need = sum(v-20 for p, v in raw)
    stock = 6-need+onions-3*plates
    free = [b for b in k.bridge if b not in it]
    if not free:
        return None
    if x==1:
        due = hot and plates<len(hot) and (stock>=5 or min(t)<8 or h<34)
        dest = k.plates[0] if due else k.onions[0]
        act = k.first[dest][s]
        if act==5 and not due and (onions>=need or onions>=3):
            return 4
        return act
    if x==3 and onions>=need:
        if not hot or y in (5,9) or plates:
            return 4
        side = [b for b in k.counters if b not in k.bridge and b not in it and s in k.dist[b]]
        if side:
            return k.first[min(side, key=lambda c:k.dist[c][s]+.45*k.link[c,k.plates[0]])][s]
        return None
    if x==5 and (not hot or plates>=len(hot)):
        return 4 if y in (3,9) or onions else None
    if x not in (3,5):
        return None
    back = k.plates[0] if x==3 and stock>=4 and not plates else k.onions[0]

    def price(b):
        # The supplier's next trip and the recipient's pickup trip overlap.
        # Penalize the slower side and use total travel as a secondary cost.
        ds = k.dist[b][s]
        arrival = k.dist[b][q]
        if y==3 and raw:
            arrival = min(k.dist[p][q]+k.link[p,b] for p,u in raw)
        elif y==9:
            g = k.goals[0]
            arrival = k.dist[g][q]+k.link[g,b]
        target = raw if x==3 else hot
        pot = min(k.link[b,p]+(2*(u-21)+.16*k.link[p,k.goals[0]] if x==3
                  else .29*u+.65*k.link[p,k.goals[0]]) for p,u in target)
        home = k.link[b,back]
        return max(ds+home,arrival+pot)+.32*(ds+home+pot+arrival)
    return k.first[min(free,key=price)][s]


def clear(k, z, i):
    # After both pots have stalled for 45 steps, give a partner who is
    # depositing unusable items an empty slot to deliver the missing item.
    s,x,y,t,it = z[i],z[2+i],z[3-i],z[4],dict(z[5])
    if x==9:
        return None
    need = 5 if max(t)<=20 and x!=5 else 3 if min(t)>20 and x!=3 else None
    if need is None or y==need or any(it.get(c)==need for c in k.bridge):
        return None
    refuse = [c for c in k.bridge if c in it]
    if not refuse and x==1:
        return None
    standby = [c for c in k.counters if c not in k.bridge and s in k.dist[c] and c not in it]
    if not standby:
        return None
    cells = refuse if x==1 else standby
    return k.first[min(cells,key=lambda c:k.dist[c][s])][s]


def choose(e, obs, old):
    k,i = e.k,e.role
    if (not e.response.unseen or not k.bridge or k.w<7 or len(k.onions)!=1
            or len(k.plates)!=1 or len(k.goals)!=1 or len(k.pots)!=2):
        return old(e,obs)
    z=encode(k,obs)
    if not hasattr(e,'motion23'):
        e.motion23=Match()
    r=e.motion23
    r.update(k,z,i)
    def keep():
        return r.sent(old(e,obs))
    if z[i] in k.feed:
        # A shared cooking tile cannot absorb parallel replenishment.
        if k.link[k.pots[0],k.pots[1]]<=2 or k.link[k.onions[0],k.plates[0]]<4:
            return keep()
        if r.n<16 or min(r.mistake)<3 or r.error()<.137 or r.held>33 or r.freeze>29 or r.repeat>=5:
            return keep()
        a=supply(k,z,i,obs['remaining'])
    else:
        if r.quiet<45:
            return keep()
        a=clear(k,z,i)
    if a is None:
        return keep()
    e.exchange.clear()
    e.response.reset_motion()
    return r.sent(a)



