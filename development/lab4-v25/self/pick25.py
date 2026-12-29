"""Static geometric counter preferences for a sequence of independent searches."""
from functools import lru_cache
from stock25 import choices

@lru_cache(16)
def propose(k):
    rows=choices(k)
    types={h:[(v,c,h) for v,c,g,*_ in rows if g==h]for h in (1,2,3)}
    allrows=[r[:3]for r in rows]
    def heads(labels):
        i={}
        for char in labels:
            h='.ops'.index(char);j=i.get(h,0)
            if j<len(types[h]):yield types[h][j]
            i[h]=j+1
    result=[]
    nfaces=sum(sum(d==1 for d in k.dist[c].values())for c in k.onions+k.plates+k.pots+k.goals)+len(k.floor)
    def add(group):
        entries={}
        for _,c,h in group:
            entries[c]=entries.get(c,0)|(1<<h)
        n=nfaces+sum(sum(d==1 for d in k.dist[c].values())for c in entries)
        if n>64 or not entries:return
        key=tuple(sorted(entries.items()))
        if key not in result:result.append(key)
    shared=any(sum(d==1 for d in k.dist[c].values())>=2 for c in k.counters)
    add(allrows[:2])
    if shared:
        for s in ('os','op','oo','ss','ps'):add(heads(s))
        add(heads('oop'));add(heads('oos'))
    else:
        for s in ('oo','ss','ops','op','os'):add(heads(s))
    return tuple(result[:6])

