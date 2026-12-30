"""Choose a working side of a pot using the remaining cook time and the trip out."""
from functools import lru_cache
@lru_cache(2300)
def approaches(k,s):
    targets={p:[]for p in k.pots}
    offsets=(-k.w,k.w,1,-1)
    queue=[(s,1,5)];seen={s}
    for u,d,a in queue:
        c=u//4+offsets[u%4]
        if c in targets:
            targets[c].append((u,d,a,min(k.dist[x][u]for x in k.goals)))
        for j,v in enumerate(k.moves[u][:4]):
            if v not in seen:
                seen.add(v)
                queue.append((v,d+1,j if d==1 else a))
    return targets
def intervene(z,a,mode):
    if mode<2 or z.h[0]!=5 or z.option not in (2,3)or z.blocked or a==5:return a
    s,q=z.p;k=z.k;c=z.cells[z.option];wait=z.timer[z.option-2]
    if wait>20 or z.goal!=c:return a
    faces=approaches(k,s)[c]
    if len(faces)<2:return a
    _,base,_,cost=faces[0]
    best=start=max(base,wait+1)+cost;ret=a;w=k.w
    gap=abs(s//4//w-q//4//w)+abs(s//4%w-q//4%w)
    if mode in (3,4,7) and gap<=2:return a
    if mode in (5,6) and z.h[1]==5:return a
    if mode==8 and wait<3:return a
    for pose,d,first,home in faces[1:]:
        duration=max(wait+1,d)+home
        if duration>=best or mode in (4,6,9)and duration>start-2:continue
        if mode in (3,5,7)and d>max(base,wait+1)+(mode==7):continue
        nxt=k.moves[s][first]//4
        if nxt==q//4 or pose//4==q//4:continue
        if first<4 and gap<=2 and nxt==k.moves[q][q%4]//4:continue
        if mode!=10 and nxt==z.previous[0]and nxt!=s//4:continue
        best=duration;ret=first
    return ret
def install(pilot,mode):
    base=pilot.macro
    def walk(self,params,mix=1):
        return intervene(self,base(self,params,mix),mode)
    pilot.macro=walk

