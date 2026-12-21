"""Counter relay with online pickup tracking and reversible cook / supply roles."""
from cache9 import applies
def choose(actor,z,r,mode):
    k,i=actor.k,actor.i
    if actor.unseen or not applies(k) or r<=24:return None
    j=1-i
    s,o,h,g,ts=z[i],z[j],z[2+i],z[2+j],z[4]
    items=dict(z[5])
    y,x=divmod(s//4,9);v,u=divmod(o//4,9)
    if not hasattr(actor,'prev10'):
        actor.prev10=None;actor.take10=0;actor.drop10=0;actor.last10=500
        actor.stall10=0; actor.idle10=0;actor.service10=0;actor.plate10=0
    old=actor.prev10;actor.prev10=z
    if old:
        actor.stall10=actor.stall10+1 if old[i]//4==s//4 else 0
        actor.idle10=actor.idle10+1 if old[2+j]==g else 0
        if old[2+j]==1 and g==3 and u==4:
            actor.take10+=1;actor.last10=r
        if old[2+j]==3 and g==1 and u>=4:actor.drop10+=1
        if old[2+j]==9 and g==1:actor.service10+=1
        if g==5:actor.plate10=r
    if mode in ('final','sharp','quick'):
        from finish import finish
        return finish(actor,z,r,mode)
    if mode in ('second','front','low','high'):
        from priority import setqueue
        return setqueue(actor,z,r,mode)
    if mode in ('ally','fast','timed','tight'):
        from cycle import cycle
        return cycle(actor,z,r,mode)
    if mode in ('detour','near','pass','aim'):
        from hold10 import follow
        return follow(actor,z,r,mode)
    if actor.acc<14 or min(actor.scores)<.2*actor.acc:return None
    if actor.stall10>=3:return None
    seen=actor.take10>0
    active=actor.last10-r<46
    quick=mode in ('light','left','stock3')
    priority=(30,21,39,12) if quick else (30,39,21,12)
    stock=[c for c in priority if items.get(c)==3]
    available=[c for c in priority if c not in items]
    target=None
    req=sum(max(0,t-20) for t in ts)-int(g==3)
    cooking=min(ts)<=20
    if mode in ('stock3','supply','left'):
        if x>2 or h not in (1,3):return None
        if actor.idle10>26 or min(ts)<=8 and g!=5 and not seen:return None
        cap=3 if mode=='stock3' else 2
        if mode=='supply' and active:cap=4
        if len(stock)>=cap:return None
        if h==1 and (u>2 or g!=1 or v>=y):target=9
        elif h==3 and available and y<5:target=available[0]
    else:
        if h==9:target=17
        if h==5:
            if cooking:
                target=min((c for c,t in zip(k.pots,ts) if t<=20),key=lambda c:max(k.dist[c][s],ts[k.pots.index(c)]+1))
                if k.first[target][s]==5 and ts[k.pots.index(target)]>0:return 4
            else:return None
        if h in (3,1) and x<=2:
            cap=3 if active else 2
            if mode=='light':cap=2
            if h==1:
                if y>=5 and stock and ts[1]>20:return None
                if u<=2 and g==1 and v<y:return None
                if len(stock)>=cap and req<=len(stock):return None
                target=9
            elif len(stock)<cap and available and y<5:
                target=available[0]
            else:
                if ts[1]>20:target=32
                elif ts[0]>20:target=6
                else:return None
        if h in (3,1) and x>=3:
            service=cooking and g not in (5,9) and (x>4 or u<4 or actor.idle10>=12 or min(ts)<=10)
            if h==1:
                if service:target=61
                elif stock and ts[1]>20:
                    target=min(stock,key=lambda c:k.dist[c][s]+k.link[c,32])
                elif req>0:target=9
                else:return None
            elif ts[1]>20 and (x<=5 or ts[0]>20 and ts[0]>=ts[1]):target=32
            elif ts[0]>20:target=6
            elif ts[1]>20:target=32
            else:return None
    if target is None:return None
    a=k.first[target][s]
    if a<4 and k.moves[s][a]//4==o//4:
        d=k.detour(s,o//4,target)
        if d<0:return None
        return d
    return a




