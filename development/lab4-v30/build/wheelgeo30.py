"""Put a kitchen on a circular coordinate axis with station arrivals on both sides."""
from functools import lru_cache
import numpy as np
@lru_cache(32)
def order(k):
    assert k.ring and not k.bridge and len(k.pots)==2
    delta=(-k.w,k.w,1,-1)
    nodes=[min(k.floor)]
    while len(nodes)<len(k.floor):
        s=nodes[-1]
        nodes.append(min(s+d for d in delta if s+d in k.floor and s+d not in nodes))
    n=len(nodes)
    assert 6<=n<=24 and nodes[-1]-nodes[0] in delta
    def faces(c):
        return [(node*4+j) for node in nodes for j,d in enumerate(delta)if node+d==c]
    def metric(c):
        def dt(cs):return min(k.dist[c][u]for a in cs for u in faces(a))
        return (3*dt(k.onions)+dt(k.plates)+dt(k.goals),c)
    pots=tuple(sorted(k.pots,key=metric))
    groups=(k.onions,k.plates,pots[:1],pots[1:],k.goals)
    kind={c:j+1 for j,things in enumerate(groups)for c in things}
    kind.update({c:6 for c in k.counters})
    # Integer tensor used identically by the inference and native training code.
    z=np.zeros(64*32+256,'i')
    z[:6]=n,len(k.onions),*pots,k.plates[0],k.goals[0]
    z[6:6+n]=nodes
    loc={c:j for j,c in enumerate(nodes)}
    for c,u in loc.items():z[32+c]=u
    for c,v in kind.items():z[114+c]=v
    table=z[256:].reshape(32,64)
    for j,cell in enumerate(nodes):
        row=table[j]
        row[:2]=[delta.index(nodes[(j+sgn)%n]-cell)for sgn in (1,-1)]
        sides=sorted((kind[cell+d],cell+d,i)for i,d in enumerate(delta)if cell+d not in loc)
        assert len(sides)==2
        for a,(ty,c,d) in enumerate(sides):
            start=j
            other=[loc[s//4]for s in faces(c) if s//4!=cell]
            across=max(other,key=lambda u:min((u-j)%n,(j-u)%n),default=j)
            reach=min((across-j)%n,(j-across)%n)
            u=2+7*a
            row[u:u+7]=[ty,c,d,across,reach,min(k.dist[p][4*nodes[across]+q] for p in pots for q in range(4)),
                        min(k.dist[o][4*cell+q] for o in k.onions for q in range(4))]
        for g,things in enumerate(groups):
            opts=[(loc[s//4],s%4)for thing in things for s in faces(thing)]
            f=min(((u-j)%n,d)for u,d in opts)
            b=min(((j-u)%n,d)for u,d in opts)
            row[16+4*g:20+4*g]=(*f,*b)
            # A task may be shortened if carried across one of the inner walls.
            row[36+g]=min(k.dist[a][4*cell+r]for a in things for r in range(4))
    return z,tuple(k.pots.index(c)for c in pots),delta
