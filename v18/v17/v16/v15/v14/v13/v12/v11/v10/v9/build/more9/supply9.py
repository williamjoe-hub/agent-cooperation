"""Build and consume a private cache across the left wall of the public two-room kitchen."""
def applicable(k):
    return k.w==9 and k.onions==(9,) and k.plates==(61,) and k.pots==(6,32) and k.goals==(17,)
def propose(actor,z,r,mode):
    k,i=actor.k,actor.i
    if not applicable(k) or r<=31:return None
    j=1-i
    s,q,h,g,ts,items=z[i],z[j],z[i+2],z[j+2],z[4],dict(z[5])
    x=s//4%9;y=s//4//9;X=q//4%9;Y=q//4//9
    if not hasattr(actor,'westPrev'):
        actor.westPrev=None; actor.westStall=actor.westReceived=actor.westTaken=0
        actor.westPass=False
    old=actor.westPrev
    actor.westPrev=z
    if old:
        actor.westStall=actor.westStall+1 if s//4==old[i]//4 else 0
        if old[j+2]==1 and g==3:
            actor.westTaken+=1
            if X==4:actor.westReceived+=1
    if actor.acc<6 or actor.westStall>=3:return None
    if actor.acc>20 and min(actor.scores)<.15*actor.acc:return None
    if h not in (1,3) or max(ts)<=20:return None
    if min(ts)<=12 and g!=5 and actor.westReceived<1:return None
    relay=[30,21,39,12] if mode=='west' else [30,39,21,12]
    stocked=[c for c in relay if items.get(c)==3]
    capacity = 2 if mode!='one' or actor.westReceived else 1
    needed=sum(max(0,t-20) for t in ts)-(g==3)
    if x<=2:
        if g==1 and X<3 and Y<y and h==1:return None
        if h==1:
            if len(stocked)>=needed:return None
            if y>=5 and stocked and ts[1]>20:return None
            goal=9
        elif len(stocked)<min(needed-1,capacity) and y<5:
            goal=next((c for c in relay if c not in items),None)
        elif ts[1]>20:
            goal=32
        else:return None
    elif (x==4 or y==5 and x<=5) and ts[1]>20:
        if h==1:
            goal=min(stocked,key=lambda c:k.dist[c][s]+k.link[c,32],default=None)
        else:goal=32
    else:return None
    if goal is None:return None
    b=k.first[goal][s]
    if b<4 and k.moves[s][b]//4==q//4:
        d=k.detour(s,q//4,goal)
        return d if d>=0 else None
    return b
