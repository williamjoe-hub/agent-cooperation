"""Transfer options generated from the observed geometry, independent of episode history."""
from itertools import combinations
def prepare(k):
    # Costs before and after handing over an item may use different sides of the counter.
    pots=k.pots
    sources=((),k.onions,k.plates,k.pots)
    dests=((),pots,pots,k.goals)
    faces={c:tuple(s for s,d in k.dist[c].items() if d==1) for c in k.counters}
    dm=k.dist
    parts=[]
    for h in (1,2,3):
        for p in pots:
            u,v=(sources[h][0],p)if h!=3 else(p,k.goals[0])
            j=pots[0]if p!=pots[0]else pots[1]
            rate=[]
            for c,places in faces.items():
                if not places:continue
                src=min(places,key=dm[u].get);dst=min(places,key=dm[v].get)
                a=dm[u][src];b=dm[v][dst]
                c1=k.link[u,c];c2=k.link[c,v];d=k.link[u,v];ret=k.link[v,u]
                run=a+b+c1+c2-d-ret
                onward=dm[j][dst] if h<3 else dm[k.plates[0]][dst]
                base=run+.28*(c1+c2)+.30*abs(a-b)+.23*onward-.32*(src!=dst)
                swap=c1+c2+.45*onward+.58*b+.22*a-.35*(src!=dst)
                period=max(c1+a,c2+b)+.17*(c1+c2)+.22*onward-.24*(src!=dst)
                rate.append((c,base,swap,period,src!=dst))
            parts.append((h,p,rate))
    return parts
def union(*pairs):
    chosen={}
    for c,h in pairs:
        chosen[c]=chosen.get(c,0)|(1<<h)
    return tuple(sorted(chosen.items()))
def possibilities(k,wide=0):
    parts=prepare(k)
    visited=set()
    candidates=[]
    def add(entry):
        if len(entry)>3 or entry in visited:return
        visited.add(entry)
        candidates.append(entry)
    add(())
    for j in range(1,4):
        cells={}
        for h,p,rate in parts:
            r=sorted(rate,key=lambda x:(x[j],x[0]))
            if not r:return candidates
            cells[h,p]=r
            if j==1 or wide:
                for record in r[:2+wide]:add(union((record[0],h)))
        arms=[];options={}
        for h in (1,2,3):
            options[h]=[cells[h,p][0][0]for p in k.pots]
            arms.append((min((cells[h,p][0]for p in k.pots),key=lambda x:x[j])[0],h))
            add(union(*((c,h)for c in options[h])))
        for a,b in combinations(arms,2):add(union(a,b))
        add(union(*arms))
        for p in k.pots:
            a,b,c=[(cells[h,p][0][0],h)for h in (1,2,3)]
            add(union(a,b));add(union(a,c));add(union(a,b,c))
            if wide:
                add(union(a,(cells[1,p][1][0],1)))
                add(union(a,(cells[1,p][1][0],1),c))
        add(union(*((c,1)for c in options[1]),arms[1]))
        add(union(*((c,1)for c in options[1]),arms[2]))
    return candidates

