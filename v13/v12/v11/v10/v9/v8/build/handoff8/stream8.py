"""Just-in-time staging in a short three-bay pass."""
def supply(k,z,i,rem,args):
    lo,mid,hi,lag,bank,tail,plan=args
    s,h,v,ts,items=z[i],z[2+i],z[3-i],z[4],z[5]
    d,L,F=k.dist,k.link,k.first
    stock=dict(items)
    free=[b for b in k.bridge if b not in stock]
    plates=(v==5)+sum(hh==5 for b,hh in items if b in k.bridge)
    onions=(v==3)+sum(hh==3 for b,hh in items if b in k.bridge)
    need=sum(max(0,t-20) for t in ts)
    extra=6-need+onions-3*plates
    left=need-onions
    plate=extra>=6 or min(ts)<=lag and not plates and extra>=tail or rem<24 and min(ts)<=20 and not plates
    if h==1:
        if plate:return F[k.plates[0]][s]
        source=k.onions[int((s//4>=k.onions[1] or extra>=5 and plan==1) and extra<3+lo)]
        return F[source][s]
    if h==5:
        if not free:return 4
        target=k.bridge[mid]
        if target in stock and bank==1:target=min(free,key=lambda b:d[b][s]+.4*k.relay[b])
        return F[target][s]
    if left<=0 and (bank<=1 or v!=5 and v!=9):return 4
    target=k.bridge[1] if (s//4>=k.onions[1] and extra<3+lo or extra>=5 and plan==1) else k.bridge[0]
    if target in stock and hi and free:target=min(free,key=lambda b:d[b][s]+1.1*k.relay[b])
    return F[target][s]

