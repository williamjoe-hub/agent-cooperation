"""Clear surplus ingredients after prolonged failure to unload a soup or reach a plate."""
def clear(r,k,z,i,t,mode):
    s,q,x,y,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if s not in k.feed or r.n<31 or r.error()<.18:return
    full=max(ts)<=20
    busy=y==9 and r.held>=18
    dry=full and r.ready>=13 and y!=5
    if not(busy or dry):return
    d=k.dist
    def go(cells,f=None,wait=False):
        cells=[c for c in cells if s in d[c]]
        if cells:
            c=min(cells,key=f or (lambda c:d[c][s]))
            a=k.first[c][s]
            return 4 if wait and a==5 else a
    loose=[c for c in k.bridge if it.get(c)==3]
    plates=[c for c in k.bridge if it.get(c)==5]
    free=[c for c in k.bridge if c not in it]
    side=[c for c in k.counters if c not in k.bridge and c not in it]
    if busy:
        if mode==1:return
        if x==1:
            if len(loose)>1:return go(loose)
            if not plates:return go(k.plates)
            if loose:return go(loose)
            return go(k.onions)
        if x==3 and loose:return go(side)
        if free:return go(free,lambda c:d[c][s]+.7*min(k.link[c,g]for g in k.goals))
    if dry:
        if x==3:return go(side)
        if x==5 and free:return go(free,lambda c:d[c][s]+1.4*d[c][q])
        if loose:return go(loose,lambda c:d[c][s]+.45*d[c][q])
        if not plates:return go(k.plates)
        if mode==3 and len(plates)==1 and free:return go(k.plates)
        if y==3:
            if len(plates)==1 and r.ready%35>=25:return go(plates)
            return go(free,lambda c:d[c][q],True)
        return go(k.onions,wait=True)
