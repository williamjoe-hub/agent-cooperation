"""Restrict counter transactions to productive sides of the kitchen."""
from stock25 import choices
from functools import lru_cache
@lru_cache(64)
def profile(k):
    directions={}
    rows=choices(k)
    for _,c,h,source,goal,d,p in rows:
        faces=[s for s,v in k.dist[c].items()if v==1]
        a,b=[None,(k.onions,k.pots),(k.plates,k.pots),(k.pots,k.goals)][h]
        start={s:min(k.dist[v].get(s,90)for v in a)for s in faces}
        end={s:min(k.dist[v].get(s,90)for v in b)for s in faces}
        for s in faces:
            rec=directions.setdefault((s,c),[0,0])
            if s==source or (start[s]==min(start.values()) and end[s]>=end[source]):rec[0]|=1<<h
            if s==goal or (end[s]==min(end.values()) and start[s]>=start[goal]):rec[1]|=1<<h
    return {k:tuple(v)for k,v in directions.items()}

def sides(k,s,c,mask):
    a,b=profile(k)[s,c]
    return a&mask,b&mask

@lru_cache(40)
def select(k):
    rows=choices(k)
    by={h:[q for q in rows if q[2]==h]for h in (1,2,3)}
    if not rows:return {}
    out={}
    def offer(label,sequence,taken):
        d={}
        for _,c,h,*_ in sequence:d[c]=d.get(c,0)|(1<<h)
        size=len(k.floor)+sum(sum(v==1 for v in k.dist[c].values())for c in (*k.onions,*k.plates,*k.pots,*k.goals,*d))
        if size>64 or not d:return
        key=tuple(sorted(d.items())),taken
        if key not in out.values():out[label]=key
    aliases={'.ops'[h]:v for h,v in by.items()}
    def ranked(desc):
        for letter,bins in aliases.items():
            yield from bins[:desc.count(letter)]
    offer('top',rows[:4],2)
    offer('wide',rows[:7],1)
    offer('supply',list(ranked('ooops')),2)
    offer('trio',list(ranked('ooppss')),1)
    offer('tri',list(ranked('ops')),2)
    offer('buffer',list(ranked('ooooopp')),1)
    offer('far',list(ranked('opsss')),2)
    offer('doubles',list(ranked('ooo')),3)
    offer('soups',list(ranked('ssss')),1)
    return out

