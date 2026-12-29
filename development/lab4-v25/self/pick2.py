"""Distinguish local cooling buffers and two-sided supply positions."""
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
    faces={c:sum(d==1 for d in k.dist[c].values())for c in k.counters}
    nfaces=sum(sum(d==1 for d in k.dist[c].values())for c in k.onions+k.plates+k.pots+k.goals)+len(k.floor)
    def add(group,cap=3):
        entries={}
        for _,c,h in group:
            entries[c]=entries.get(c,0)|(1<<h)
        n=nfaces+sum(faces[c]for c in entries)
        if n>64 or not entries:return
        key=tuple(sorted(entries.items())),min(len(entries),cap)
        if key not in result:result.append(key)
    if not allrows:return ()
    shared=[c for c,v in faces.items()if v>1]
    columns={c%k.w for c in shared}
    multi=not k.ring and len(columns)>=2
    top=allrows[:2]
    same=len(top)>1 and top[0][1]==top[1][1]
    if same and sorted(r[2]for r in top)==[1,2]:
        add(heads('oop'))
    elif k.ring and top[0][2]==1:
        add(heads('op'))
    else:add(top)
    if not shared:
        add(heads('ss'))
        add(heads('oops'),1)
        add(heads('oo'))
    else:
        if multi and top[0][2]==3:add(types[3][1:3])
        add(heads('os'))
        add(heads('op'))
        if k.ring:
            add(top)
            add(heads('oops'),1)
        else:
            if top[0][2]==1:
                add(heads('oos'))
                add(heads('oo'))
            else:
                add(heads('oo'))
                add(heads('ss'))
        add(top)
    return tuple(result[:3])


