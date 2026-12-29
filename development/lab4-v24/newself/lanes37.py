"""Single-face counter passes allow two cooks to reverse along a one-wide ring."""
from exchange34 import distances,Plan as Parent,Swap
from cadence24b import market,room
from vault35 import Depot

def lane(k,sh=2,extra=1,slack=6,balance=.30,prior=.35,aux=False):
    old=list(market(k,sh))
    remain=room(k,old)
    present={c for c,h,f,g in old}
    faces,d=distances(k)
    entries={}
    for h,sources,targets in ((3,k.onions,k.pots),(5,k.plates,k.pots),(9,k.pots,k.goals)):
        for source in sources:
            for target in targets:
                for src in faces[source]:
                    for dst in faces[target]:
                        direct=d[src][dst]
                        if direct<4:continue
                        rows=[]
                        for c in k.counters:
                            for f in faces[c]:
                                for g in faces[c]:
                                    a,b=d[src][f],d[g][dst]
                                    detour=a+b-direct
                                    if detour>slack or max(a,b)>direct+1:continue
                                    rank=detour+balance*abs(a-b)+prior*(f==g)+.08*(c not in present)
                                    if h==3:rank-=.08
                                    entries.setdefault((c,h,f,g),100.)
                                    rows.append((rank,(c,h,f,g)))
                        for r,e in sorted(rows)[:extra]:
                            entries[e]=min(entries[e],r)
    for rec,r in sorted(entries.items(),key=lambda row:row[1]):
        if r>=100 or rec in old:continue
        c,h,f,g=rec
        if c not in present:
            if remain<len(faces[c]):continue
            remain-=len(faces[c]);present.add(c)
        old.append(rec)
    if aux:
        for _,h,f,g in old[:]:
            if f==g:continue
            for c in k.counters:
                if c not in present and remain<len(faces[c]):continue
                for pose in faces[c]:
                    if pose//4!=g//4:continue
                    if c not in present:
                        present.add(c);remain-=len(faces[c])
                    item=(9 if h in (3,5)else 3)
                    e=(c,item,pose,pose)
                    if e not in old:old.append(e)
    return tuple(old)

class Plan(Parent):
    def __init__(self,k,cap=90000,lag=2,sh=2,scale=1.12,gap=4,extra=1,slack=6,balance=.30,prior=.35,aux=False,swap=1,near=4,anyone=False,count=1):
        arms=lane(k,sh,extra,slack,balance,prior,aux)
        if anyone:
            def actor(k,arms,lag,gap):
                g=Depot(k,arms,lag,gap,keep=0,count=count,side=1,allow=2)
                g.put={h:tuple((y,s,False)for y,s,_ in rows) for h,rows in g.put.items()}
                return g
        else:actor=None
        super().__init__(k,cap,lag,sh,scale,gap,swap,near,actor=actor,custom=arms)

