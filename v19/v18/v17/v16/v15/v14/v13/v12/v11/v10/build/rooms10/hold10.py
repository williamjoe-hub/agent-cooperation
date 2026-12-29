"""Counter selection under observed center-lane occupancy."""
def follow(actor,z,r,mode):
    k,i=actor.k,actor.i
    j=1-i
    s,o,h,g,ts=z[i],z[j],z[2+i],z[2+j],z[4]
    state=s//4;mate=o//4;items=dict(z[5])
    y,x=divmod(state,9);v,u=divmod(mate,9)
    if actor.acc<14 or min(actor.scores)<.2*actor.acc:return None
    if actor.idle10>=9 and mate in (31,40,22):
        if h==3 and ts[1]>20:
            goal=32
        elif h==1 and ts[1]>20 and min(ts)>20:
            if mate==31 and items.get(39)==3:goal=39
            else:goal=9
        elif h==1 and min(ts)<=20 and g not in (5,9):
            goal=61
        else:goal=None
        if goal is not None:
            if k.first[goal][s]==5:return 5
            path=k.detour(s,mate,goal)
            if path>=0:return path
    if mode=='detour':return None
    if actor.stall10>=3:return None
    if mode=='near':
        if x<=2 and h==3 and y<=4 and u==4 and g==1 and mate in (22,31,40) and mate-1 not in items:
            return k.first[mate-1][s]
        return None
    if mode=='pass' and not actor.take10:return None
    if mode=='aim' and actor.take10==0 and actor.acc>=45:return None
    if x<=2 and h in (1,3) and actor.idle10<20 and u>=4:
        if min(ts)<=10 and g not in (5,9) and actor.last10-r>25:return None
        counters=[30,39,21,12]
        if u==4 and mate in (22,31,40) and g==1 and mate-1 not in items:
            counters.remove(mate-1);counters.insert(0,mate-1)
        if len([c for c in counters if items.get(c)==3])>=3:return None
        if h==1:
            goal=9
        else:
            if y==5:return None
            goal=next((c for c in counters if c not in items),None)
        if goal is not None:return k.first[goal][s]
    return None
