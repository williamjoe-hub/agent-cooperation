"""Identify opposite faces and independent sides of a shared stove."""
if __name__=='__main__':import paired25
from functools import lru_cache
from work13 import area
from robust import journeys

@lru_cache(128)
def sides(k):
    if area(k)not in (2,3) or any(len(row)!=1 for row in (k.onions,k.plates,k.goals)):return ()
    steps=(-k.w,k.w,1,-1)
    neighbors={x:tuple(x+d for d in steps if x+d in k.floor)for x in k.floor}
    faces=lambda c:{c+d for d in steps if c+d in k.floor}
    stations={c:faces(c)for c in k.onions+k.plates+k.goals+k.pots}
    o,b,g=k.onions[0],k.plates[0],k.goals[0]
    out=[]
    for p in k.pots:
        if len(stations[p])<2:continue
        for cut,adj in neighbors.items():
            if len(adj)>3:continue
            seen={cut}
            groups=[]
            for x in adj:
                if x in seen:continue
                seen.add(x)
                bfs=[x]
                for u in bfs:
                    for v in neighbors[u]:
                        if v not in seen:
                            seen.add(v)
                            bfs.append(v)
                groups.append(set(bfs))
            if len(groups)<2:continue
            for a in groups:
                if not(a&stations[p] and a&stations[o]):continue
                paths_a=journeys(k,next(iter(a))*4,cut)
                for z in groups:
                    if a is z or not all(z&stations[c]for c in (p,b,g)):continue
                    paths_b=journeys(k,next(iter(z))*4,cut)
                    def distance(paths,c,d):
                        return min(len(m)for f,_ in paths[c]for _,m in journeys(k,f,cut)[d])
                    cycle=distance(paths_a,p,o)+distance(paths_a,o,p)
                    trip=distance(paths_b,g,b)+distance(paths_b,b,p)+distance(paths_b,p,g)
                    if cycle>20 or trip>32:continue
                    bottleneck=1 if stations[o]<=a else 0
                    fee=max(3*cycle,trip)+.23*(3*cycle+trip)-2*bottleneck
                    out.append((fee,p,cut,cycle,trip,a,z))
    return tuple(sorted(out,key=lambda r:r[:5]))

def summarize():
    from paired25 import core,initial,layout,ranges
    import sys
    for j in ranges(sys.argv[1]):
        k=core.kitchen(initial(layout(j),0))
        info=sides(k)
        if not info:continue
        fee,p,cut,cycle,trip,a,z=info[0]
        print(j,'p',p,'split',cut,'cycle',cycle,'serve',trip,'rooms',len(a),len(z),'alternatives',len(info),flush=True)
if __name__=='__main__':summarize()


