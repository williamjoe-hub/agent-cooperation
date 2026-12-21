def setqueue(actor,z,r,mode):
    k,i=actor.k,actor.i
    s,o,h,g,ts=z[i],z[1-i],z[2+i],z[3-i],z[4]
    y,x=divmod(s//4,9);v,u=divmod(o//4,9)
    if actor.acc<14 or min(actor.scores)<.2*actor.acc or actor.stall10>=3:return None
    if h!=3 or x>2 or y>=5 or max(ts)<=20:return None
    if min(ts)<=12 and g!=5 and not actor.take10:return None
    items=dict(z[5])
    relay=(30,39,21,12)
    selected=[c for c in relay if items.get(c)==3]
    missing=sum(max(0,t-20) for t in ts)-(g==3)
    if len(selected)>=min(2,missing-1):return None
    if mode=='second':order=(30,21,39,12)
    elif mode=='front':order=(21,30,39,12)
    elif mode=='low':order=(39,30,21,12)
    elif mode=='high':order=(12,21,30,39)
    else:return None
    dest=next((c for c in order if c not in items),None)
    if dest is None:return None
    a=k.first[dest][s]
    if a<4 and k.moves[s][a]//4==o//4:return None
    return a
