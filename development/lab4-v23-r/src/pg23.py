"""Batch ingredient pickup across the interior wall on the public two-stove room."""
from dynamics import encode
from robust import journeys

# Interior counter cells, ordered from the onion end of the corridor.
SHELVES=(12,21,30,39)

def cross_wall(e,z):
    k,i=e.k,e.role
    s,q,h,ts,items=z[i],z[1-i],z[i+2],z[4],dict(z[5])
    p=s//4;block=q//4
    if block==getattr(e,'prev23',None):e.wait23+=1
    else:e.prev23=block;e.wait23=0
    e.seen23[p]=e.tick23
    e.tick23+=1
    if getattr(e,"oldH",None)!=(h,ts,z[5]):
        e.oldH=(h,ts,z[5]);e.vis23={};e.t23=0
    e.vis23[p]=e.vis23.get(p,0)+1
    stuck=e.vis23[p]
    e.t23+=1
    # Change the approach after repeated visits to the same cell. The phase
    # stays local to this episode and does not depend on external randomness.
    if stuck>=3 or e.t23>15:
        e.trapped23=getattr(e,'trapped23',0)+1
        if e.trapped23%5 in (0,1):
            return ((e.tick23*13+7)*8191)%31%5
    routes=[journeys(k,s,-1),journeys(k,s,block)]
    if stuck>2:routes.reverse()
    def path(f,face=None):
        for table in routes:
            for end,r in table.get(f,()):
                if face is not None and end//4!=face:continue
                a=r[0]
                if stuck>=3 and a!=5:
                    options=[]
                    for j,m in enumerate(k.moves[s][:4]):
                        if m//4 in (block,p):continue
                        d=next((len(leg)for en,leg in journeys(k,m,-1).get(f,()) if face is None or en//4==face),1000)
                        options.append((2*d+3*e.vis23.get(m//4,0),j))
                    if options and (stuck%6!=0 or k.moves[s][a]//4==block):return min(options)[1]
                if k.moves[s][a]//4==block and e.wait23>=3:
                    options=[(e.seen23.get(m//4,-1),j)for j,m in enumerate(k.moves[s][:4])if m//4 not in (block,p)]
                    if options and e.wait23%8<4:return min(options)[1]
                return a
        return 4
    need=ts[1]-20
    stock=[c for c in SHELVES if items.get(c)==3]
    if h==1:
        if stock and (p%9>=4 or len(stock)>=need):
            # Pick up on the stove side of the wall.
            c=min(stock,key=lambda x:abs(x//9-p//9))
            return path(c,c+1)
        return path(9)
    if p%9<=2 and len(stock)<min(need-1,2):
        # Leave up to two ingredients on the left before crossing with the last.
        c=next((x for x in SHELVES if x not in items),None)
        if c is not None:return path(c,c-1)
    return path(32,31)

def choose(e,obs,old):
    if not hasattr(e,'start23'):
        r=getattr(e,'forecast',None)
        if not r or r.n<10 or r.error()<.265 or r.clan!=2:return old(e,obs)
        e.start23=True;e.seen23={};e.tick23=0
    i=e.role;z=encode(e.k,obs)
    h=z[i+2]
    if h not in (1,3) or min(z[4])<=20:return old(e,obs)
    active=bool(e.tick23) and any(c in SHELVES and a==3 for c,a in z[5])
    if not active:
        r=e.forecast
        if r.clan!=2 or r.n<18 or r.prob[2]-max(r.prob[:2])<1.25:return old(e,obs)
        # Only start a batch if the other cook is away from the ingredient
        # side and has not been following a common shortest-path policy.
        if not (z[i]//4 in (10,11,19,20) and h==3 and z[1-i]//4%9>=5 and e.forecast.error()>.42):
            return old(e,obs)
    if e.tick23 and e.t23>14 and e.oldH==(h,z[4],z[5]):return old(e,obs)
    return cross_wall(e,z)

