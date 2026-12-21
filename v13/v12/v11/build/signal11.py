"""Cook-side inventory signalling for delayed supplies. Development variants."""
def modify(a,z,h,call,m):
    k,i=a.k,a.i
    if not k.bridge or z[i] in k.feed or not a.unseen:return call(a,z,h)
    s,q,x,y,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    stock=dict(it);tt=400-h
    last=getattr(a,'previous11',None)
    a.previous11=z
    if last is not None:
        a.wait11=a.wait11+1 if last[3-i]==y else 0
        if y==3 and last[3-i]==1:a.fetched11+=1
    else:a.wait11=0;a.fetched11=0
    onions=[b for b in k.bridge if stock.get(b)==3]
    busy=min(t)<=20
    if m>=10 and a.wait11>=24 and y==1 and not busy and not onions:a.flag11=True
    if m>=10 and not getattr(a,'flag11',False):return call(a,z,h)
    if m>=10:m-=10
    if busy or h<=42:return call(a,z,h)
    if m in (1,2,3) and x==3 and y==1 and not onions and a.wait11<[0,28,60,160][m]:
        # keep the pending ingredient in hand until further supply is visible
        p=k.pots[t.index(min(t))]
        b=k.first[p][s]
        return b if b!=5 else 4
    if m in (4,5) and x==1 and onions and len(onions)<min(3 if m==5 else 2,min(t)-20) and a.wait11<80:
        return 4
    if m in (6,7) and x==3:
        if m==6 or min(t)==23:return k.first[k.pots[-1]][s]
        return k.first[k.pots[t.index(min(t))]][s]
    if m in (8,9) and x==3:
        if t[0]==t[1]:
            a.favor11=1 if m==9 else int(k.dist[k.pots[0]][q] if q in k.dist[k.pots[0]] else k.pots[0]<k.pots[1])
        return k.first[k.pots[getattr(a,'favor11',1)]][s]
    return call(a,z,h)

