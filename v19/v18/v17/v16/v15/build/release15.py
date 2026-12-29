"""Try alternative arrangements if the other worker has blocked every useful station."""
from robust import journeys

def blocked(r,z,k,i):
    s,q,x,y,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if r.idle<12 or r.held<12 or r.quiet<10:
        r.excursion=[]
        return
    block=q//4
    routes=journeys(k,s,block)
    if (any(p in routes for p in k.pots) and any(p in routes for p in k.goals) and
        any(p in routes for p in k.plates) and any(p in routes for p in k.onions)):
        return
    if y in (5,9) and min(ts)<20 and r.idle<25:return
    if not hasattr(r,'excursion') or getattr(r,'gate',None)!=block:
        r.excursion=[]
        r.tried={}
        r.gate=block
    if r.excursion:
        return r.excursion.pop()
    shelf=dict(it)
    if x==1:
        options=[p for p in k.onions+k.plates if p in routes]+list(shelf)
    elif x==9:
        options=list(k.goals)
    else:
        options=[p for p in k.counters if p not in shelf and (len(shelf)<3 or p in k.pots)]
        options.extend(p for p,t in zip(k.pots,ts) if (t>20 if x==3 else t==0))
    if not options:return
    moves=[]
    for target in options:
        for face,path in routes.get(target,()):
            key=(x,target,face)
            cost=len(path)+r.tried.get(key,0)*13.
            if x==1 and target in shelf:cost-=6
            if target in k.plates:cost-=1.5
            if target in k.goals or target in k.pots:cost-=50
            moves.append((cost,key,path))
    if not moves:return
    _,key,best=min(moves)
    r.tried[key]=r.tried.get(key,0)+1
    r.excursion=list(reversed(best[1:]))
    return best[0]

