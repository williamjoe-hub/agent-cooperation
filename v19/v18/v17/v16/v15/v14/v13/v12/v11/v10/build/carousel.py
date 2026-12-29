"""A two-sided shelf can buffer two onions while both cooks walk around the ring."""
def place(a,z,h,default,style):
    k=a.k;i=a.i
    if k.w!=8 or k.onions!=(35,36) or k.pots!=(3,4) or not k.ring or a.unseen or h<33:return default
    if a.acc<12 or min(a.scores)<.155*a.acc:return default
    s,q,x,y,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    pos=s//4;other=q//4
    if x not in (1,3) or max(ts)<=20:return default
    shelves=(19,20)
    waiting=[c for c in shelves if items.get(c)==3]
    need=sum(max(0,t-20) for t in ts)-int(y==3)
    if style==21 and (min(ts)<=10 and y!=5):return default
    if style==22 and (min(ts)<=18 and y!=5):return default
    if style==23 and other>=25 and min(ts)<21:return default
    if style==24 and min(ts)<=9 and y!=5 and not waiting:return default
    if style==25 and min(ts)<=7 and y!=5:return default
    if style==26 and min(ts)<=10:return default
    dest=None
    if 25<=pos<=30:
        if x==3:
            c=pos-8
            if c not in shelves or c in items:return default
            cap=1 if style==24 or (other>=25 and style==23) else 2
            if len(waiting)>=min(need-1,cap):return default
            dest=c
        else:
            if len(waiting)>=need or not waiting or pos in (25,30):return default
            if min(ts)<15 and y!=5 and style!=20:return default
            free=[c+16 for c in shelves if c not in items]
            dest=min(free or k.onions,key=lambda c:k.dist[c][s])
    elif 9<=pos<=14:
        if x==1:
            if not waiting:return default
            if min(ts)<6 and y!=5 and style in (23,24,26):return default
            dest=min(waiting,key=lambda c:k.dist[c][s]+.5*min(k.link[c,p] for p,t in zip(k.pots,ts) if t>20))
        else:
            if not waiting and style!=25:return default
            dest=min((p for p,t in zip(k.pots,ts) if t>20),key=lambda p:k.dist[p][s]+3*ts[p-3])
    if dest is None:return default
    b=k.first[dest][s]
    if k.moves[s][b]//4==other:return default
    return b

