"""Schedule replenishment against a rolling estimate of cook and supplier arrival."""
from dynamics import encode
from switch14 import Match
def deck(k,z,i,mode):
    s,q,x,y,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    d=k.dist
    supply=s in k.feed
    empty=[c for c in k.bridge if c not in it]
    ready=[c for c in k.bridge if c in it]
    hot=[(p,u) for p,u in zip(k.pots,t) if u<=20]
    raw=[(p,u) for p,u in zip(k.pots,t) if u>20]
    need=sum(u-20 for p,u in raw)
    plates=(y==5)+sum(it[c]==5 for c in ready)
    onions=(y==3)+sum(it[c]==3 for c in ready)
    if supply:
        batch=6-need+onions-3*plates
        due=batch>=5 or hot and not plates and (min(t)<=6 or batch>=4)
        if mode==2:due=batch>=4 or hot and not plates
        if mode==3:due=batch>=6 or hot and not plates and min(t)<=4
        if mode==4:due=batch>=5 or hot and not plates and min(t)<=3
        if x==1:
            station=min(k.plates if due else k.onions,key=lambda c:d[c][s])
            a=k.first[station][s]
            if a==5 and ((not due and onions>=min(need,3)) or not empty):return 4
            return a
        if x==3 and onions>=need:return 4
        if x==5 and not hot and mode!=2:return 4
        if not empty:return 4
        nextstation=k.plates if x==3 and batch>=4 else k.onions
        def price(c):
            ds,dq=d[c][s],d[c][q]
            pot=min((k.link[c,p]+.18*k.link[p,k.goals[0]]+((v-21)*2.4 if x==3 else .2*v)
                     for p,v in (raw if x==3 else hot)),default=k.relay[c])
            if mode==4:return ds+.93*pot+.25*dq
            back=min(k.link[c,p] for p in nextstation)
            return max(ds,dq)+.42*ds+.34*back+1.08*pot+(.25*dq if y==1 else 0)
        return k.first[min(empty,key=price)][s]
    if x==9:return k.first[k.goals[0]][s]
    if x==3:
        if not raw:return
        p,_=min(raw,key=lambda h:d[h[0]][s]+(h[1]-21)*6+.13*k.link[h[0],k.goals[0]])
        return k.first[p][s]
    if x==5:
        if not hot:return
        p,u=min(hot,key=lambda h:max(h[1]+1,d[h[0]][s])+k.link[h[0],k.goals[0]])
        a=k.first[p][s]
        return 4 if u and a==5 else a
    items=[(c,it[c],0)for c in ready]
    if y in (3,5) and empty:
        c=min(empty,key=lambda c:(d[c][q],d[c][s]))
        items.append((c,y,d[c][q]+1-i))
    values=[]
    for c,item,eta in items:
        delay=max(d[c][s],eta)
        if item==3:
            for p,u in raw:
                cost=delay+k.link[c,p]+(u-21)*3.8+.12*k.link[p,k.goals[0]]
                values.append((cost,c,eta))
        elif item==5:
            for p,u in hot:
                cost=max(delay+k.link[c,p],u+1)+.65*k.link[p,k.goals[0]]-(10 if mode==5 else 6)
                values.append((cost,c,eta))
    if values:
        _,c,eta=min(values)
        act=k.first[c][s]
        if act==5 and eta>1:return 4
        return act
def signal(e,obs,mode,old):
    if not hasattr(e,'relay16'):e.relay16=Match()
    k,i=e.k,e.role
    r=e.relay16
    z=encode(k,obs)
    r.update(k,z,i)
    feed=z[i] in k.feed
    a=None
    if r.n>=12 and r.error()>.166 and obs['remaining']>=32 and (feed if mode<=4 else not feed):
        if r.amber:r.amber-=1
        elif r.freeze>=22 or r.quiet>=32:r.amber=16
        else:a=deck(k,z,i,mode)
    if a is None:
        if r.mode:e.response.reset_motion();r.mode=False
        return r.sent(old(e,obs))
    r.mode=True
    return r.sent(a)

