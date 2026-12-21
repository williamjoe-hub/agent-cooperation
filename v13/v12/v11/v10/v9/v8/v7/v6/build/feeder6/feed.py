"""Experimental supply policies. The switch uses observed deviations only."""
def setup(name):
    global mode
    mode=name.split('+')

def provision(actor,z):
    k,i=actor.k,actor.i
    if len(k.bridge)<4 or z[i] not in k.feed:return None
    if not getattr(actor,'replenishing',False):
        if not actor.special or actor.generic.error <=.21:return None
        actor.replenishing=True
    actor.special=True
    s,q,h,v=z[i],z[1-i],z[2+i],z[3-i]
    stock=dict(z[5]); pots=z[4]; d=k.dist
    before=getattr(actor,'hatch_prev',None)
    actor.hatch_prev=z
    actor.flat=1+getattr(actor,'flat',0) if before and before[4]==pots else 0
    if 'safe' in mode or 'wait' in mode or 'wait22' in mode:
        actor.stuck=getattr(actor,'stuck',False) or actor.flat>=(22 if 'wait22' in mode else 36)
        if not actor.stuck or 'safe' in mode and actor.flat<15:
            actor.hatch_prev=before
            import hatch
            return hatch.provision(actor,z)
    if before and before[4]==pots and ('snap' in mode or v==before[3-i]):
        actor.hatch_delay+=1
    else:actor.hatch_delay=0
    thresh=10 if 'snap' in mode else 23
    free=[b for b in k.bridge if b not in stock]
    occ=[b for b in k.bridge if b in stock]
    actor.idle=1+getattr(actor,'idle',0) if before and before[4]==pots else 0
    actor.same=1+getattr(actor,'same',0) if before and v==before[3-i] else 0
    if before and before[3-i]==9 and v==1:actor.done=True
    if 'guard' in mode and not getattr(actor,'done',False):thresh=23
    if 'conservative' in mode and min(pots)!=0:thresh=23
    if 'dynamic' in mode and v!=1 and actor.same<10:thresh=23
    if 'holdplate' in mode and min(pots)==0 and v==3:
        if h==5:return 4
        visible=[b for b in occ if stock[b]==5]
        if h==1:return k.first[min(visible or k.plates,key=lambda b:d[b][s])][s]
        if h==3 and visible:return reset(k,z,i,actor)
    if ('hide' in mode and v==3 or 'hide9' in mode and v in (3,9) or 'late' in mode and actor.same>=10 and v==3) and min(pots)==0:
        if h==5: return 4
        plates=[b for b in occ if stock[b]==5]
        onions=[b for b in occ if stock[b]==3]
        if h==1:
            target=min(plates or onions or k.plates,key=lambda b:d[b][s])
            return k.first[target][s]
        if h==3 and 'persist' in mode: return 4
        if h==3 and plates:return reset(k,z,i,actor)
    if ('stop' in mode and min(pots)==0 and v==3 or 'stop9' in mode and min(pots)==0 and v in (3,9)):
        return 4
    if 'reset' in mode and actor.idle>=13 and v!=1 or 'reset5' in mode and actor.idle>=5 and v!=1 or 'hold' in mode and actor.same>=10 and v!=1:
        return reset(k,z,i,actor)
    if 'recover' in mode and actor.idle>=10 and v==3 or 'avoid' in mode and v==3 and min(pots)==0 or 'empty' in mode and min(pots)==0 and v not in (1,5):
        return reset(k,z,i,actor)
    if actor.hatch_delay>=thresh:
        spaces=[b for b in free if b!=getattr(actor,'hatch_source',None)]
        if h==1 and occ:
            want=5 if min(pots)==0 else 3
            goal=min(occ,key=lambda b:(stock[b]!=want,d[b][s]))
            actor.hatch_source=goal
            return k.first[goal][s]
        if h!=1 and spaces:
            goal=min(spaces,key=lambda b:d[b][q])
            a=k.first[goal][s]
            if a==5:actor.hatch_delay=0
            return a
    need=sum(max(t-20,0) for t in pots)
    onions=(v==3)+sum(stock[b]==3 for b in occ)
    plates=v==5 or any(stock[b]==5 for b in occ)
    urgent=min(pots)<=20
    if 'pause' in mode and urgent: need=0
    if 'early' in mode and min(pots)==21 and v==3:urgent=True
    if h==1:
        due=urgent and not plates
        target=min(k.plates if due else k.onions,key=lambda c:d[c][s])
        a=k.first[target][s]
        if a==5 and (not free or (not due and onions>=min(1 if 'one' in mode else 2,need))):return 4
        return a
    if h==3 and onions>=need:
        staging=[c for c in k.counters if c not in k.bridge and c not in stock and s in d[c]]
        if not staging:return 4
        return k.first[min(staging,key=lambda c:d[c][s])][s]
    if not free:return 4
    def score(b):
        if 'nearest' in mode:return d[b][s]+.9*d[b][q]+.4*k.relay[b]
        if 'meet' in mode:return max(d[b][s],d[b][q])+.5*k.relay[b]
        if 'fixed' in mode:return k.relay[b]+.25*d[b][s]
        if 'short' in mode:return d[b][s]
        return d[b][s]+1.1*k.relay[b]
    target=min(free,key=score)
    return k.first[target][s]


def reset(k,z,i,actor):
    s,q,h,v=z[i],z[1-i],z[2+i],z[3-i]
    d=k.dist; stock=dict(z[5])
    if h==1:
        items=[b for b in k.bridge if b in stock]
        if not items: return 4
        target=min(items,key=lambda b:(stock[b]!=5,d[b][s]))
    else:
        staging=[c for c in k.counters if c not in k.bridge and c not in stock and s in d[c]]
        if not staging: return 4
        target=min(staging,key=lambda b:d[b][s])
    return k.first[target][s]

