"""Rank candidate counters by their access from both ends of a supply run."""
from functools import lru_cache

@lru_cache(8)
def choices(k):
    itemsets=((1,k.onions,k.pots),(2,k.plates,k.pots),(3,k.pots,k.goals))
    values={}
    for h,src,dst in itemsets:
        for v in src:
            for w in dst:
                for c in k.counters:
                    f=[s for s,d in k.dist[c].items()if d==1]
                    for x in f:
                        for y in f:
                            l=k.dist[v][x];r=k.dist[w][y]
                            d=l+r-k.link[v,w]
                            local=x==y
                            p=l if h==3 else r
                            metric=d+0.16*abs(l-r)+0.28*p+local-0.85*(h==1)
                            key=c,h
                            values[key]=min(values.get(key,(999,)),(metric,c,h,x,y,d,p))
    return sorted(values.values())


def selections(k):
    rows=choices(k)
    shelves={h:[(v,c,h)for v,c,j,*_ in rows if h==j]for h in (1,2,3)}
    result={}
    groups={}
    def save(name,pairs):
        material={}
        for _,c,h in pairs:
            material[c]=material.get(c,0)|(1<<h)
        key=tuple(sorted(material.items()))
        if key and key not in groups:
            groups[key]=name
            result[name]=key
    def pick(hs):
        count={}
        for h in hs:
            i=count.get(h,0)
            count[h]=i+1
            if len(shelves[h])>i:yield shelves[h][i]
    def selected(hs):
        save(hs,pick(['.ops'.index(h)for h in hs]))
    save('top',[row[:3]for row in rows[:2]])
    for tag in ('oo','op','os','ps','pp','ss'):selected(tag)
    for h in range(1,4):
        if len(shelves[h])>=3:
            save('wide'+str(h),[shelves[h][0],shelves[h][2]])
    save('ones',pick((1,2,3)))
    save('more',[row[:3]for row in rows[:3]])
    for tag in ('oop','oos','ops','oss','opp'):selected(tag)
    if rows:
        c=rows[0][1]
        save('counter',[(0,c,h)for h in (1,2,3)])
    if shelves[1]:
        c=shelves[1][0][1]
        save('split',list(pick((1,1)))+[(0,c,2)])
    return result

