def repair(ep,z,rem,mode):
    k=ep.k;i=ep.role
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d,F=k.dist,k.first
    if mode>=10:
        from chef_final import react
        return react(ep,z,rem)
    if min(ts)>20 or h in (5,9):return None
    plates=[c for c,item in it if item==5 and s in d[c]]
    onions=[c for c,item in it if item==3 and c in k.bridge]
    spare=[c for c in k.counters if c not in k.bridge and s in d[c] and c not in dict(it)]
    def go(items):return F[min(items,key=lambda c:d[c][s])][s] if items else None
    if plates:
        if h==1 and (mode==9 or min(ts)<=2):return go(plates)
        return None
    if v==5:return None
    if max(ts)<=20:
        if mode in (5,6,7) and onions and h==1:return go(onions)
        if h==3 and (mode==5 or mode==7):return go(spare)
        if mode in (6,8):
            c=min(k.bridge,key=lambda c:k.link[k.plates[0],c])
            return 4 if F[c][s]==5 else F[c][s]
    if mode==7 and min(ts)==0 and h==3 and max(ts)==21:
        return go(spare)
    return None
