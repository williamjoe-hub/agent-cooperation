"""Return-to-shelf work cycles for a partner occupied with serving."""
from option25 import paths,FAR
from functools import lru_cache
from itertools import permutations

@lru_cache(32)
def inventory(k):
    if k.bridge or len(k.onions)!=1 or len(k.pots)!=2:return ()
    o=k.onions[0]
    def faces(c):
        return tuple(j for j,t in k.dist[c].items()if t==1)
    stations=tuple(c for c in k.counters if len(faces(c))>=2)
    result=[]
    for s in faces(o):
        for j,p in enumerate(k.pots):
            def dist(order):
                x=s;total=0
                for c in order:
                    r=paths(k,x).get(c,FAR)
                    if r.d>=90:return 999
                    total+=r.d;x=r.end
                return total
            for n in (2,3):
                simple=dist((p,)+(o,p)*(n-1))
                moves=[]
                for count in range(1,n):
                    for start in permutations(stations,count):
                        prefix=tuple(v for c in start for v in (c,o))+(p,)
                        for end in permutations(start):
                            schedule=prefix+tuple(v for c in end for v in (c,p))+(o,p)*(n-count-1)
                            cost=dist(schedule)
                            if cost<simple:moves.append((cost,schedule))
                if moves:result.append((s,j,n,simple,tuple(sorted(moves))))
    return tuple(result)

