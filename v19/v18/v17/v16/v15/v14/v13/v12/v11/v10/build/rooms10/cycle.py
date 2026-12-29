def cycle(actor,z,r,mode):
    k,i=actor.k,actor.i
    j=1-i
    s,o,h,g,ts=z[i],z[j],z[2+i],z[2+j],z[4]
    me=s//4;mate=o//4;items=dict(z[5])
    y,x=divmod(me,9);v,u=divmod(mate,9)
    if actor.acc<14 or min(actor.scores)<.18*actor.acc:return None
    if actor.stall10>=3 or h not in (1,3):return None
    serve=actor.plate10>=r and actor.plate10-r<58
    if mode=='ally' and not serve:return None
    if mode=='fast' and min(ts)<8 and not serve:return None
    if mode=='timed' and x>4:return None
    if min(ts)<=4 and g not in (5,9) and actor.plate10-r>=25:return None
    lanes=(12,21,30,39) if mode=='tight' else (30,21,39,12)
    cache=[c for c in lanes if items.get(c)==3]
    free=[c for c in lanes if c not in items]
    missing=max(0,ts[1]-20) if ts[1]>20 else 3
    if h==1:
        if x<=2 and y<5:
            target=9
        elif cache and ts[1]>20:
            target=min(cache,key=lambda c:k.dist[c][s]+k.link[c,32])
        elif x>4:
            return None
        else:target=9
    elif x<=2 and y<5 and len(cache)<missing-1 and free:
        target=free[0]
    elif ts[1]>20 or ts[1]<7:
        target=32
    elif x<=2 and y<5 and free:
        target=free[0]
    else:return None
    b=k.first[target][s]
    if b==5 and h==3 and target==32 and ts[1]<=20:return None
    if b<4 and k.moves[s][b]//4==mate:return None
    return b
