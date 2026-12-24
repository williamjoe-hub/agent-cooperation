"""Predict where one's teammate is trying to make the next exchange."""
def action(ep,z,r,mode):
    k=ep.k;i=ep.role
    if len(k.bridge)<4:return None
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    occ=dict(it);t=400-r
    prev=getattr(ep,'seen9',None)
    if prev is None:
        ep.t9=t;ep.history9={};ep.approach9={};ep.path9={}
    elif v!=prev[3-i]:
        ep.t9=t
        ep.approach9={}
        stock=dict(prev[5])
        for b in k.bridge:
            if stock.get(b)!=occ.get(b):
                item=stock.get(b) if v!=1 else occ.get(b)
                if item!=None:ep.history9[item,b]=min(4,ep.history9.get((item,b),0)+1)
    elif prev[1-i]!=q:
        for b in k.bridge:
            ep.approach9[b]=ep.approach9.get(b,0)*.8+d[b][prev[1-i]]-d[b][q]
    ep.seen9=z
    wait=t-ep.t9
    free=[b for b in k.bridge if b not in occ]
    if s in k.feed:
        if v!=1 or h==1 or not free:return None
        if any(x==h for c,x in it if q in d[c]):return None
        if h==5 and min(ts)>20:return None
        if h==3 and sum(max(0,u-20) for u in ts)==0:return None
        if mode==40 and wait<8:return None
        if mode==41 and wait<4:return None
        best=min(free,key=lambda b:d[b][q]+.25*k.relay[b]-.45*ep.history9.get((h,b),0)-.4*ep.approach9.get(b,0))
        if d[best][q]>(1 if mode in (40,42) else 3):return None
        if d[best][s]+.5*k.relay[best]>min(d[b][s]+.5*k.relay[b] for b in free)+3:return None
        return F[best][s]
    if h!=1 or v==1 or not free:return None
    if it and any(c in k.bridge for c,x in it):return None
    if v==5 and min(ts)>20 or v==3 and max(ts)<=20:return None
    nearest=min(free,key=lambda b:d[b][q])
    if mode==40 and d[nearest][q]>2:return None
    if mode==41 and not ep.history9:return None
    def predict(b):
        return d[b][q]+(.85 if mode==42 else 1)*k.relay[b]-.8*ep.history9.get((v,b),0)-.45*ep.approach9.get(b,0)
    best=min(free,key=predict)
    if d[nearest][q]==1:best=nearest
    if mode==43 and d[nearest][q]>1 and ep.history9.get((v,best),0)<2:return None
    return F[best][s]

