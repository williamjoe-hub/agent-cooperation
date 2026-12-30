"""Candidate cross-traffic transfers, including single-face counters on narrow loops."""
from functools import lru_cache
from freight24 import layout

@lru_cache(32768)
def pickup(k,s,q,h,v,ts,mode):
    work=layout(k)
    d,L=k.dist,k.link
    o,b,x=k.onions[0],k.plates[0],k.goals[0]
    raw=tuple((p,t)for p,t in zip(k.pots,ts)if t>20)
    hot=tuple((p,t)for p,t in zip(k.pots,ts)if t<=20)
    if h==3 and not raw or h==5 and not hot:return ()
    if h==3 and v==5 and min(ts)>6 or h==5 and v==5:return ()
    if h==3:down=tuple((p,1.25*(t-21))for p,t in raw)
    elif h==5:down=tuple((p,.3*L[p,x]+.15*t)for p,t in hot)
    else:down=((x,0),)
    reset=o if h in (3,9) else b
    if h==3 and min(ts)==21 and v in (1,3) and mode==6:reset=b
    onward=min(d[p][s]+price for p,price in down)
    options={}
    for c in k.counters:
        t=d[c][s]
        if t>min(12,onward+4):continue
        if v==1:arrive=d[c][q]
        elif v==3 and raw:arrive=min(d[p][q]+L[p,c]+1.3*(clock-21)for p,clock in raw)
        elif v==5 and hot:arrive=min(max(d[p][q],clock+1)+L[p,x]+L[x,c]for p,clock in hot)
        elif v==9:arrive=d[x][q]+L[x,c]
        else:continue
        faces=work.faces[c]
        back=L[c,reset]
        recv=min(L[c,p]+cost for p,cost in down)
        one=len(faces)==1
        if one and not k.ring and mode!=6:continue
        delivered=max(t+1+one,arrive)+recv
        cost=max(delivered,t+back)+.22*(delivered+t+back)+.19*t+.7*one
        if mode==5:cost=.7*delivered+.53*(t+back)+.15*t+.19*recv+1.8*one
        key=faces[0][0]//4 if one else -c
        if key not in options or cost<options[key][0]:options[key]=(cost,c)
    return tuple(c for _,c in sorted(options.values())[:3 if mode==6 else 2])

