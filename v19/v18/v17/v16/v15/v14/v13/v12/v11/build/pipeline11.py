"""Prioritize the faster ingredient supplier in split kitchens."""
def advice(a,z,h,call,m):
    # Predictive response until we have some evidence that this is a different style.
    k,i=a.k,a.i
    default=call(a,z,h)
    if h<(17 if m>=48 else 25) or a.acc<(4 if m>=48 else 10) or (m<48 and min(a.scores)<.125*a.acc):return default
    j=1-i
    s,q,x,y,ts,it=z[i],z[j],z[2+i],z[2+j],z[4],z[5]
    d=k.dist
    O=next(c for c in k.onions if s in d[c])
    B=next(c for c in k.plates if s in d[c])
    X=next(c for c in k.goals if s in d[c])
    right=min(k.link[O,p]for p in k.pots)<=3
    stock=dict(it)
    free=[p for p,t in zip(k.pots,ts) if t>20]
    busy=[p for p,t in zip(k.pots,ts) if t<=20]
    pot=min(k.pots,key=lambda p:ts[k.pots.index(p)])
    eta=min(ts)
    a.ready11=getattr(a,'ready11',0)+1 if eta==0 else 0
    if 10<=m<20:
        if not right:return default
        wait=[7,10,13,16,21,26,32,45,70,150][m-10]
        if x==9:t=X
        elif x==5:
            if not busy: return default
            t=pot
        elif x==3:
            if free:
                t=min(free,key=lambda p:d[p][s]+(ts[k.pots.index(p)]-21)*4)
            elif y==5 or a.ready11<wait:
                if d[pot][s]<=1:return 4
                t=pot
            else:
                t=min((c for c in k.counters if c not in stock and s in d[c]),key=lambda c:d[c][s],default=None)
        elif a.ready11>=wait and y!=5:t=B
        else:t=O
    elif 20<=m<30:
        if right:return default
        wait=[-1,1,3,5,7,9,11,13,16,19][m-20]
        if x==9:t=X
        elif x==5:
            if not busy:return default
            t=pot
        elif x==3:
            if not free:return default
            t=min(free,key=lambda p:d[p][s]+4*(ts[k.pots.index(p)]-21))
        elif busy and (y!=5 or len(busy)==2) and (not free or eta<=wait):t=B
        else:t=O
    elif 30<=m<60:
        if not right:return default
        if x in (5,9):return default
        if x==3:
            if not free:
                if not busy or (eta==0 and a.ready11>10 and y!=5):return default
                if d[pot][s]<=1:return 4
                t=pot
            else:t=min(free,key=lambda p:(ts[k.pots.index(p)]-21)*5+d[p][s])
        elif (not busy or y==5 or y==9 and eta>0 or
              a.ready11<([0,1,2,3,4,5,6,7,8,9,11,14,17,22,30,42,60,99,7,9,13,20,30,45,90][m-30]) and (bool(free) or y!=3)):t=O
        else:t=B
    if t==None:return default
    move=k.first[t][s]
    if move!=default:
        a.reset_motion()
        a.last=a.generic.last=move
    return move


