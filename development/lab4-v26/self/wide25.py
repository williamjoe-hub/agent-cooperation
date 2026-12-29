"""Distributed shelves for repeated deliveries to more than one pot."""
from stock25 import choices

def lines(k):
    groups={}
    rows=choices(k)
    hrows={h:[(v,c,h)for v,c,g,*_ in rows if g==h]for h in (1,2,3)}
    walls=[c for c in k.counters if sum(d==1 for d in k.dist[c].values())>1]
    allrows=[row[:3]for row in rows]
    def heads(hs):
        counts={}
        for h in hs:
            t='.ops'.index(h);i=counts.get(t,0);counts[t]=i+1
            if i<len(hrows[t]):yield hrows[t][i]
    def add(label,cards):
        out={}
        for _,c,h in cards:
            mask=out.get(c,0)
            if h>4:mask=(mask&~(1<<(h-4)))|(1<<h)
            elif not (mask&(1<<(h+4))):mask|=1<<h
            out[c]=mask
        key=tuple(sorted(out.items()))
        if key not in groups:groups[key]=label
    add('top',allrows[:2]);add('mix',allrows[:3]);add('many',allrows[:4])
    for tag in ('os','op','oop','oos','ops','ooo','ooss','oops','opp','oss'):
        add(tag,heads(tag))
    for h,src,dst in ((1,k.onions,k.pots),(2,k.plates,k.pots),(3,k.pots,k.goals)):
        # Try a separate access line for each burner.
        centers=[]
        for a in src:
            for b in dst:
                options=[]
                for c in k.counters:
                    u=k.link[a,c];v=k.link[c,b]
                    cost=u+v+0.30*(u if h==3 else v)+0.1*abs(u-v)
                    options.append((cost,c,h))
                best=min(options)
                if best not in centers:centers.append(best)
        name='.ops'[h]
        add('each'+name,centers)
        extra=3 if h==1 else 1
        add('reach'+name,centers+hrows[extra][:1])
        if len(hrows[h])>=3:
            add('pair'+name,hrows[h][1:3])
        if k.ring or len({c%k.w for c in walls})<2:continue
        dual=[]
        for a in src:
            for b in dst:
                for c in walls:
                    for d in walls:
                        if c%k.w==d%k.w:continue
                        u,m,v=k.link[a,c],k.link[c,d],k.link[d,b]
                        cost=u+m+v-k.link[a,b]+0.15*(u+v)+0.13*m
                        dual.append((cost,c,d))
        if not dual:continue
        dual.sort()
        if dual[0][0]>3.5:continue
        value,c,d=dual[0]
        chain=[(value,c,h),(value,d,h+4)]
        add('chain'+name,chain)
        if h==1:
            other_start=next((p for p in hrows[h]if p[1]%k.w==c%k.w and p[1]!=c),None)
            other_end=next((p for p in hrows[h]if p[1]%k.w==d%k.w and p[1]!=d),None)
            if other_start:add('multi1',chain+[other_start])
            if other_end:add('multi2',chain+[(other_end[0],other_end[1],h+4)])
            add('chaintray',chain+hrows[3][:1])
            add('chainplate',chain+hrows[2][:1])
    return groups


