"""Precommit the nearer server to a plate while final ingredients are on the way."""
def proposal(a,z,h,call,m):
    k,i=a.k,a.i
    act=call(a,z,h)
    s,q,x,y,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    d=k.dist
    O=next(c for c in k.onions if s in d[c])
    if min(k.link[O,p]for p in k.pots)<=3:return act
    B=next(c for c in k.plates if s in d[c])
    X=next(c for c in k.goals if s in d[c])
    gap,margin=[(23,23),(22,23),(21,23),(21,16),(21,9),(22,14),(22,9),(21,5),(22,5),(23,10)][m-80]
    free=[p for p,t in zip(k.pots,ts) if t>20]
    busy=[p for p,t in zip(k.pots,ts) if t<=20]
    pot=min(k.pots,key=lambda p:ts[k.pots.index(p)])
    eta=min(ts)
    if x==9:t=X
    elif x==3:
        if not free:return act
        t=min(free,key=lambda p:(ts[k.pots.index(p)]-21)*4+d[p][s])
    elif x==5:
        if busy:t=pot
        else:
            t=min(k.pots,key=lambda p:(ts[k.pots.index(p)]-21)*5+d[p].get(q,1))
    elif y==5 and len(busy)<2:t=O
    elif busy:t=B if eta<=margin or not free else O
    else:t=B if eta<=gap else O
    move=k.first[t][s]
    if x==5 and move==5 and eta>0:move=4
    if move!=act:
        a.reset_motion()
        a.last=a.generic.last=move
    return move

