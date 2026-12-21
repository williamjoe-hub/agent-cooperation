def receive(ep,z,t,mode):
    i=ep.role
    if z[2+i]!=3:return None
    ts=z[4]
    if mode>=10 and (z[3-i]!=1 or z[5]):return None
    if mode==11 and min(ts)!=21:return None
    if mode==12 and ts not in ((21,22),(22,21)):return None
    if mode==13 and t>=60:return None
    if mode==9 and ts not in ((21,22),(22,21)):return None
    if t<20 and mode==8:return None
    if min(ts)>20 and max(ts)!=min(ts):
        return ep.k.first[ep.k.pots[ts.index(min(ts))]][z[i]]
    return None

def send(ep,z,t,mode):
    k=ep.k;i=ep.role
    if len(k.bridge)<4:return None
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occ=dict(it);prev=getattr(ep,'observed',None)
    if prev is None:
        ep.cargo=t;ep.lastdrop=t;ep.picked={};ep.failure={};ep.recover=False;ep.stalled=False
    else:
        if prev[3-i]!=v:
            ep.cargo=t
            if prev[3-i]==1 and v in (3,5):
                for c,x in prev[5]:
                    if c not in occ and x==v and c in k.bridge:
                        ep.picked[v,c]=min(5,ep.picked.get((v,c),0)+1)
    ep.observed=z
    wait=t-ep.cargo
    if (ep.response.acc>=14 and ep.response.special) or wait>18 or min(ts)==0 and v==1 and wait>11:ep.recover=True
    if mode in (9,10) and not ep.recover:return None
    if wait>18 and v==3:ep.stalled=True
    free=[b for b in k.bridge if b not in occ]
    count=sum(x==3 and q in d[c] for c,x in it)+(v==3)
    dishes=sum(x==5 and q in d[c] for c,x in it)+(v==5)
    left=sum(max(u-20,0) for u in ts)-count
    ready=6-left-3*dishes
    active=min(ts)<=20
    strict=mode in (7,9) or ep.stalled
    target=(3 if strict else 5)
    due=ready>=target or active and dishes==0 and (min(ts)==0 or t>366 or left<=0)
    need=5 if active and min(ts)<=4 and v==1 else 3
    if wait>10 and v==1:
        # concentrate the required item around the idle cook.
        best=min(k.bridge,key=lambda b:d[b][q]+.15*k.relay[b])
        if wait>=30:
            best=k.bridge[(wait//15)%len(k.bridge)]
        if occ.get(best)!=need:
            if h==1:
                if best in occ:return F[best][s]
                cand=[c for c,a in it if a==need and s in d[c]]
                return F[min(cand or (k.plates if need==5 else k.onions),key=lambda g:d[g][s])][s]
            if h==need and best not in occ:return F[best][s]
            cand=[g for g in k.counters if s in d[g] and g not in occ and g!=best]
            if cand:return F[min(cand,key=lambda g:d[g][s]+(4 if g in k.bridge else 0))][s]
        elif wait<24:return 4
    if h==1:
        g=min(k.plates if due else k.onions,key=lambda c:d[c][s])
        a=F[g][s]
        if a==5 and not due and (left<=0 or count>=2):return 4
        return a
    if not free:return 4
    if h==3 and (left<=0 and v!=9 or strict and active and v!=5):return 4
    if h==5 and not active and t<375:return 4
    jobs=[(p,u) for p,u in zip(k.pots,ts) if (u>20)==(h==3)]
    def score(b):
        rel=min((L[b,p]+.3*price(k)[p]+(5*(u-21) if h==3 else .25*u) for p,u in jobs),default=k.relay[b])
        return d[b][s]+1.25*rel+(.55 if v==1 else 0)*d[b][q]-.5*ep.picked.get((h,b),0)
    return F[min(free,key=score)][s]
from lane9 import price
