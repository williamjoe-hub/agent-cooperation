"""When direct retries fail, leave the route clear and retreat to a nearby junction."""
from sweep import Guard as Sweep
from lane24 import walk_to
from collections import Counter

def distance(a,b):
    return abs(a%9-b%9)+abs(a//9-b//9)
class Guard(Sweep):
    def __init__(self):
        super().__init__()
        self.pulse=0;self.leave=0;self.hesitate=0;self.shift=None
        self.records=Counter();self.site=None;self.waittime=0
        self.stage=0;self.have=Counter()
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        if old is None:return
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if self.pulse:self.pulse-=1
        if self.hesitate:self.hesitate-=1
        if h!=old[2+i]:
            self.leave=0;self.hesitate=0;self.shift=None;self.records.clear();self.pulse=0
            self.site=None;self.have.clear()
        self.have[q]+=1
        if self.shift is not None:
            if distance(self.site,q)>self.stage:
                self.leave=0;self.shift=None;self.pulse=0
            if p==self.shift:self.leave=0;self.shift=None;self.pulse=0
        if self.pulse<=0:self.shift=None
    def excursion(self,k,z,i,c,mode):
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if self.shift:
            u=walk_to(k,s,self.shift,q)
            if u is not None:return u
            self.shift=None
        if self.hesitate:return
        level=(3,5,8,11)[mode%4]
        repetition=max(self.stand,self.jam,self.drift[p,q],self.local[p]-1)
        if repetition<level and self.touch<20+level:return
        if self.stay<2 and self.have[q]<level and self.touch<22:return
        variant=mode//4
        paths=None
        region=q
        if c==61 and h==1 and q==52:
            paths=(31,28,16,40,13,10)
            if variant in (1,2,7):paths=(28,31,16,13,10,40)
            if variant in (3,4,8):paths=(40,31,28,16,10,13)
            if variant in (9,10):paths=(16,28,31,38,13,19)
        if c==17 and q==16:
            paths=(40,31,13,10,46,52)
            if variant in (2,3,6):paths=(31,40,13,10,46,52)
            if variant in (4,8):paths=(52,40,31,13,10,46)
            if variant in (5,9):paths=(13,52,40,10,46,31)
        if c==6 and q==15:
            paths=(31,40,13,10,46,52)
        if c==9 and q==10:
            paths=(31,52,40,13,16)
        if variant in (1,3,5,7,8,9,10,11):
            if q in (46,47,48,49)and p%9<4 and h==3 and c in (6,32):
                paths=(20,11,19,10,29,28);region=47
            elif q in (47,48,49,50)and p%9>4 and c==9:
                paths=(33,42,52,15,34);region=49
            elif q in (40,49)and p in (22,31,40)and c==9:
                paths=(13,22,31);region=q
        if not paths:return
        ix=self.records[region]
        self.records[region]+=1
        for j in range(len(paths)):
            target=paths[(ix+j)%len(paths)]
            if p==target:continue
            u=walk_to(k,s,target,q)
            if u is not None:
                self.site=q;self.shift=target;self.pulse=16
                self.stage=int(variant>=6)
                self.hesitate=6
                return u
    def act(self,k,z,i,end,c,mode):
        if z[i]//4!=end//4:
            v=self.excursion(k,z,i,c,self.mode)
            if v is not None:return v
        return super().act(k,z,i,end,c,29)
    def plan(self,k,z,i,t,mode):
        self.mode=mode
        return super().plan(k,z,i,t,48)

