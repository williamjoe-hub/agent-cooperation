"""Prevent repeated head-on conflicts by committing to an unobstructed arc."""
from functools import lru_cache

@lru_cache(128)
def circuit(k):
    if not k.ring or k.bridge or k.feed:return None
    p=min(k.floor)
    q=None; lookup={}
    for t in range(len(k.floor)):
        if p in lookup:return None
        delta=next(d for d in (-k.w,k.w,1,-1) if p+d in k.floor and p+d!=q)
        lookup[p]=t
        p,q=p+delta,p
    return lookup if p==min(lookup) else None

def choose(a,z,h,default,style=1):
    k=a.k;i=a.i
    path=circuit(k)
    if not path or a.acc<10 or min(a.scores)<.14*a.acc:return default
    n=len(path)
    j=1-i;s=z[i];own=path[s//4];other=path[z[j]//4]
    if not hasattr(a,'progress10'):
        a.progress10=[];a.steer=0;a.free10=0;a.same10=0
    v=a.progress10
    if v and v[-1][2]!=z[2+i]:
        v.clear();a.steer=0
    if v:a.same10=a.same10+1 if v[-1][:2]==(own,other) else 0
    v.append((own,other,z[2+i]))
    if len(v)>12:v.pop(0)
    distance=min((own-other)%n,(other-own)%n)
    if style>=5 and z[i+2] in (5,9):return default
    if default==5:
        a.steer=0;return default
    if a.steer==0 and distance<=2:
        limit=(1,2,3,1,2,3,4,5)[style-1]
        revisit=len(v)>=4 and v[-1]==v[-3] and v[-2]==v[-4] and v[-2]!=v[-1]
        if a.same10>=limit or revisit:
            a.steer=min((4,6,5,7,3,5,6,8)[style-1],n//2)
            a.free10=1 if (own-other)%n<n//2 else -1
    if not a.steer:return default
    a.steer-=1
    if distance>=4 and style in (1,2,3,5):a.steer=0
    if default<4 and k.moves[s][default]//4==s//4 and z[i+2] in (5,9):return default
    target=(own+a.free10)%n
    if target==other:a.steer=0;return default
    return next(d for d,p in enumerate(k.moves[s][:4]) if path[p//4]==target)

