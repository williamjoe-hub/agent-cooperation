"""Briefly vacate a dispensing or delivery lane when the partner has stopped there."""
from functools import lru_cache
@lru_cache(256)
def walk_to(k,s,target,block):
    if s//4==target:return 4
    seen={s//4,block}
    q=[(s,None)]
    for pose,first in q:
        for a,nextpose in enumerate(k.moves[pose][:4]):
            cell=nextpose//4
            if cell in seen:continue
            seen.add(cell)
            act=a if first is None else first
            if cell==target:return act
            q.append((nextpose,act))

class Free:
    def __init__(self):
        self.blocked=0
        self.hold=0
        self.cool=0
        self.center=0
    def resolve(self,k,z,i,r,m):
        s,b,h,g=z[i],z[1-i]//4,z[2+i],z[3-i]
        p=s//4
        if r.n<15 or r.error()<.4:return
        if h==1 and g==1 and min(z[4])>20 and r.flat>=20 and p in (13,22,31) and b in (22,31,40):
            self.center+=1
            if p==13:return 1 if b!=22 or s%4==2 else 2
            if p==22:
                if b==40:return 3
                if m in (2,5,8):return 3 if s%4!=3 else 1
                return 3 if s%4!=3 and b==31 and z[1-i]%4==2 else 1
            if p==31 and b==40:return 1
        self.cool=max(0,self.cool-1)
        stuck=(h==9 and b==16)or(h==1 and b==52 and min(z[4])<=20)
        if not stuck:
            self.blocked=self.hold=0
            return
        self.blocked+=1
        if self.blocked<(18 if m<4 else 30) or self.cool:return
        if g==5 and b==52 and self.blocked<32:return
        if b==52 and g==5:
            if p==50:
                if s%4!=0:return 0
                self.hold+=1
                if self.hold>=5:self.blocked=0;self.hold=0;self.cool=5
                return 4
            return walk_to(k,s,50,b)
        if p==31:
            self.hold+=1
            if self.hold>=(18 if m in (3,5,8)else 10):
                self.blocked=0;self.hold=0;self.cool=8
            return 4
        return walk_to(k,s,31,b)

