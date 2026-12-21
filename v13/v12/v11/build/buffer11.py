"""Supply-side demand projected to the next cook-side interaction."""
from functools import lru_cache
from relay_handoff import cost

def change(a,z,h,call,m):
    k,i=a.k,a.i
    if not k.bridge or z[i] not in k.feed:return call(a,z,h)
    action=call(a,z,h)
    j=1-i
    if a.acc<11 or min(a.scores)<.15*a.acc:return action
    s,q,x,y,ts,items=z[i],z[j],z[i+2],z[2+j],z[4],z[5]
    d=k.dist; stock=dict(items)
    free=[b for b in k.bridge if b not in stock]
    if not free:return action
    plates=int(y==5)+sum(stock.get(b)==5 for b in k.bridge)
    onions=int(y==3)+sum(stock.get(b)==3 for b in k.bridge)
    left=sum(max(t-20,0) for t in ts)-onions
    extra=6-left-3*plates
    quota,pref,delta,reach=[(5,.25,0,0),(5,.25,.6,.25),(4,.25,.45,.67),(4,.7,.7,.25),(5,.12,.15,.4),(5,.4,.18,.9)][m-70]
    active=min(ts)<=20
    if x==1:
        due=extra>=quota or (active and not plates and (min(ts)<=2 or h<35))
        t=k.plates[0] if due else k.onions[0]
        act=k.first[t][s]
        if act==5 and not due and (onions>=3 or left<=0):act=4
    elif x==3 and (onions>=3 or left<=0 and y!=9):act=4
    elif x==5 and not active and h>=28:act=4
    else:
        choices=[(p,t) for p,t in zip(k.pots,ts)if(x==3)==(t>20)]
        estimate=cost(k)
        def key(b):
            score=min((k.link[b,p]+pref*estimate[p]+(3*(t-21) if x==3 else .4*t)
                for p,t in choices),default=k.relay[b])
            eta=d[b][s]
            return eta+score+reach*max(0,d[b][q]-eta)+delta*k.relay[b]
        act=k.first[min(free,key=key)][s]
    if act!=action:
        a.reset_motion()
        a.last=a.generic.last=act
    return act

