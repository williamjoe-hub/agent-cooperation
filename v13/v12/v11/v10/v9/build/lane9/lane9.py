"""Independent inventory controllers for disconnected kitchens."""
from functools import lru_cache
from cross import routes

@lru_cache(128)
def price(k):
    L=k.link
    return {p:3*min(max(L[o,b],L[b,p])+.25*(L[o,b]+L[b,p]) for o in k.onions for b in k.bridge)+min(max(L[o,b],L[b,p])+.25*(L[o,b]+L[b,p]) for o in k.plates for b in k.bridge)+L[p,k.goals[0]] for p in k.pots}

def receive(ep,z,t,mode):
    k=ep.k;i=ep.role
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    active=[(p,u) for p,u in zip(k.pots,ts) if u<=20]
    openp=[(p,u) for p,u in zip(k.pots,ts) if u>20]
    if mode==1:
        if h==3 and len(openp)==2 and min(ts)!=max(ts):
            return F[k.pots[ts.index(min(ts))]][s]
        return None
    if mode==2:
        if h==3 and openp:return F[min(openp,key=lambda x:(x[1],d[x[0]][s]))[0]][s]
        if h==5 and not active:
            cand=[g for g in k.counters if s in d[g] and g not in k.bridge and g not in dict(it)]
            if cand:return F[min(cand,key=lambda c:d[c][s])][s]
        return None
    if h==9:return F[min(k.goals,key=lambda c:d[c][s])][s]
    if h==3 and openp:
        p=min(openp,key=lambda x:(x[1],d[x[0]][s]+(.4 if mode%2==1 else 0)*price(k)[x[0]]))[0]
        return F[p][s]
    if h==5 and active:
        p=min(active,key=lambda x:max(x[1]+1,d[x[0]][s])+.25*L[x[0],k.goals[0]])[0]
        return F[p][s]
    occ=dict(it)
    free=[b for b in k.bridge if b not in occ]
    if h!=1:
        cand=[g for g in k.counters if s in d[g] and g not in occ]
        if not cand:return 4
        g=min(cand,key=lambda c:d[c][s]+(5 if c in k.bridge else 0))
        return F[g][s]
    available=[c for c,item in it if item==3 and s in d[c]]
    plates=[c for c,item in it if item==5 and s in d[c]]
    if active and plates:
        p,u=min(active,key=lambda x:x[1]);plate=min(plates,key=lambda g:d[g][s]+L[g,p])
        gap=u-d[plate][s]-L[plate,p]
        if not openp or gap<=(2 if mode<=4 else 9) or t>370 or not available and v!=3:return F[plate][s]
    if available and openp:
        p,u=min(openp,key=lambda x:x[1])
        return F[min(available,key=lambda c:d[c][s]+L[c,p])][s]
    if free:
        b=min(free,key=lambda b:d[b][q]+(.95 if mode%2==1 else 0)*k.relay[b])
        return F[b][s] if v in (3,5) or F[b][s]!=5 else 4
    return 4

def send(ep,z,t,mode):
    k=ep.k;i=ep.role
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occ=dict(it)
    free=[b for b in k.bridge if b not in occ]
    count=sum(x==3 and q in d[c] for c,x in it)+(v==3)
    dishes=sum(x==5 and q in d[c] for c,x in it)+(v==5)
    pending=sum(max(u-20,0) for u in ts)
    left=pending-count
    ready=6-left-3*dishes
    active=min(ts)<=20
    if not hasattr(ep,'cargoclk') or ep.load!=v:ep.load=v;ep.cargoclk=t
    wait=t-ep.cargoclk
    if mode in (1,2):
        if v!=1 or wait<9:return None
        target=5 if min(ts)==0 else 3 if max(ts)>20 else None
        if not target:return None
        p=k.pots[ts.index(min(ts))] if target==5 else min((p for p,u in zip(k.pots,ts) if u>20),key=lambda p:d[p][q])
        best=min(k.bridge,key=lambda b:d[b][q]+(.3 if mode==1 else 1)*L[b,p])
        if occ.get(best)==target:return 4
        if h==1:
            if best in occ:return F[best][s]
            sources=[c for c,x in it if x==target and s in d[c]]
            g=min(sources or (k.plates if target==5 else k.onions),key=lambda g:d[g][s])
            return F[g][s]
        if h==target and best not in occ:return F[best][s]
        cand=[c for c in k.counters if s in d[c] and c not in occ and c!=best]
        if cand:return F[min(cand,key=lambda c:d[c][s]+(4 if c in k.bridge else 0))][s]
        return None
    target=(4 if mode in (3,4) else 5 if mode in (5,6) else 6)
    if h==1:
        due=ready>=target or active and dishes==0 and (min(ts)==0 or t>366 or left<=0)
        g=min(k.plates if due else k.onions,key=lambda c:d[c][s])
        a=F[g][s]
        if a==5 and not due and (left<=0 or count>=2):return 4
        return a
    if not free:return 4
    if h==3 and left<=0 and v!=9:return 4
    if h==5 and not active and t<375:return 4
    jobs=[(p,u) for p,u in zip(k.pots,ts) if (u>20)==(h==3)]
    def score(b):
        rel=min((L[b,p]+.28*price(k)[p]+(5*(u-21) if h==3 else .25*u) for p,u in jobs),default=k.relay[b])
        return d[b][s]+(1.25 if mode%2 else .8)*rel
    return F[min(free,key=score)][s]
def action(ep,z,r,mode):
    if not ep.k.bridge:return None
    if mode==63:
        import universal9
        return universal9.response(ep,z,r)
    if mode==62:
        import rescue
        if z[ep.role] not in ep.k.feed or len(ep.k.bridge)<4:return None
        if z[3-ep.role]==9:ep.served9=True
        a=rescue.action(ep,z,r,20)
        if 400-r<65 or getattr(ep,"served9",False) or 400-r-ep.changed<25:return None
        return a
    if mode==61:
        import switch9
        return switch9.response(ep,z,r)
    if mode==60:
        import intercept,rescue,switch9
        if len(ep.k.bridge)==3:return switch9.response(ep,z,r)
        if z[ep.role] in ep.k.feed:return rescue.action(ep,z,r,20)
        return intercept.action(ep,z,r,43)
    if mode>=50:
        import urgent
        return urgent.action(ep,z,r,mode)
    if mode>=40:
        import intercept
        return intercept.action(ep,z,r,mode)
    if mode>=30:
        import cadence
        return cadence.action(ep,z,r,mode)
    if mode>=20:
        import rescue
        return rescue.action(ep,z,r,mode)
    if mode>=7:
        import test9
        return (test9.send if z[ep.role] in ep.k.feed else test9.receive)(ep,z,400-r,mode)
    if z[ep.role] in ep.k.feed:return send(ep,z,400-r,mode)
    return receive(ep,z,400-r,mode)

