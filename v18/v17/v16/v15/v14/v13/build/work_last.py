"""Latest feasible plating plan on opposite sides of a serving hatch."""
from functools import lru_cache
from robust import journeys
@lru_cache(16384)
def paths(k,s,c):
    return tuple((s1,path) for s1,path in journeys(k,s,-1).get(c,()))
def start(k,s,x,stock):
    if x==1:yield s,()
    elif x==3:
        yield from ((s1,path)for c in k.counters if c not in stock for s1,path in paths(k,s,c)if len(path)<=4)
@lru_cache(16384)
def final(k,z,i,h,level):
    s,q,x,y,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    stock=dict(it)
    serve=[(p,u)for p,u in zip(k.pots,t)if u<=20]
    d=k.dist
    if s in k.feed:
        if y in (5,9)or x==9 or not serve:return
        on=[c for c in k.bridge if stock.get(c)==5]
        free=[c for c in k.bridge if c not in stock]
        if not free:return
        if on and (level<2 or min(d[c][q]for c in on)<6):return
        if y==3 and h>=30 and min(t)>=7:return
        best=(999,)
        if x==5:prefix=[(s,())]
        else:
            prefix=[(a,moves+more)for b,moves in start(k,s,x,stock) for g in k.plates for a,more in paths(k,b,g)]
        for v,seq in prefix:
            if seq and x==3 and v==s:continue
            for b in free:
                deliver=len(seq)+d[b][v]
                pickup=max(deliver+i,d[b][q])
                for pot,u in serve:
                    eta=max(u+1,pickup+k.link[b,pot])+k.link[pot,k.goals[0]]
                    candidate=(eta+.24*deliver+.22*d[b][q],eta,(seq[0] if seq else k.first[b][v]))
                    if candidate<best:best=candidate
        if best[0]<999 and best[1]<=h:return best[-1]
        return
    if x==9:return k.first[k.goals[0]][s]
    if not serve:return
    best=(999,)
    for p,tm in serve:
        if x==5:prefix=[(s,())]
        else:
            prefix=[]
            for a,pre in start(k,s,x,stock):
                if x==3 and k.first[p][s]==5 and min(t)>7:continue
                for c in k.counters:
                    if stock.get(c)==5:
                        prefix.extend((v,pre+path) for v,path in paths(k,a,c))
                for hot,u in zip(k.pots,t):
                    if u>20 and x==3:
                        for v,step in paths(k,s,hot):
                            if len(step)<=4:
                                for c,held in it:
                                    if held==5:
                                        prefix.extend((w,step+more)for w,more in paths(k,v,c))
                        break
        for v,path in prefix:
            for a,trip in paths(k,v,p):
                eta=max(len(path)+len(trip),tm+1)
                total=eta+d[k.goals[0]][a]
                if total<=h:
                    moves=path+trip
                    move=moves[0] if moves[0]!=5 or len(moves)>1 or not tm else 4
                    best=min(best,(total,eta,move))
    if best[0]<999:return best[-1]
    if x==1 and y==5 and level>=1:
        spots=[b for b in k.bridge if b not in stock]
        if spots:
            c=min(spots,key=lambda b:d[b][q]+.42*d[b][s]+.5*min(k.link[b,p] for p,t0 in serve))
            return k.first[c][s]if d[c][s]>1 else 4
def close(r,k,z,i,h,m):
    if not k.bridge or h>[24,30,36,40][m%4]or r.n<25:return
    return final(k,z,i,h,(m-112)//4)

