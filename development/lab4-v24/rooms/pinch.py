"""Infer when an occupied access tile will become free and approach from the opposite side."""
from life import Guard as Basic
from oxygen import accessible
from collections import Counter
from brigade24 import SERVICE
ACCESS=dict(SERVICE)
ACCESS[6]=(15,16,24)

class Guard(Basic):
    def __init__(self):
        super().__init__()
        self.hints=Counter()
        self.spots=Counter()
        self.tries=Counter()
        self.opportunity=Counter()
        self.losses=Counter()
        self.entries=Counter()
        self.swirl=None;self.anchor=0
        self.pending=0;self.access=0
        self.rest=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        self.pending=max(0,self.pending-1)
        self.rest=max(0,self.rest-1)
        if not old:return
        s,b,h,g=old[i],old[1-i],old[i+2],old[3-i]
        p=s//4;q=b//4
        t=z[i]//4;y=z[1-i]//4
        if z[2+i]!=h:
            self.swirl=None;self.pending=0;self.tries.clear();self.entries.clear()
            self.losses.clear();self.rest=0
        for tile,v,w in ACCESS.values():
            if q!=tile:continue
            if y!=q:
                self.hints[q,y]+=1;self.hints[q,g,y]+=1
            if p in (v,w):
                key=(q,h,g,s)
                alt=v+w-p
                self.entries[q,p]+=1
                self.spots[key]+=1
                if y==alt:
                    self.opportunity[key]+=1;self.opportunity[q,s]+=1
                    if t==q:self.opportunity[q,g,h,s,'hit']+=1
                if k.moves[s][last]//4==tile:
                    self.tries[q,s]+=1
                    if t!=q:self.losses[q,s]+=1
            break
    def approach(self,k,z,i,cell,end,v):
        if cell not in ACCESS:return
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        tile,a,d=ACCESS[cell]
        if tile!=q:
            if self.pending and p in(a,d):
                u=(-9,9,1,-1).index(tile-p)
                if k.moves[s][u]//4==tile:return u
            return
        wait=(6,12,18,24,31)[v%5]
        if self.reader.hand<wait:return
        if self.rest:return
        if v>=80 and self.reader.still>17 and not self.hints[q,a]and not self.hints[q,d]:return
        target=v//5%4
        explore=v//20%4
        if p in(a,d)and self.reader.hand>wait+18 and not(self.hints[q,a]+self.hints[q,d]) and v<80:
            if self.reader.still>13:
                self.rest=31;self.swirl=None;return
        choices=[(s,4,0)]+list(accessible(k,s,q))
        def score(item):
            u,act,steps=item;x=u//4
            if x not in(a,d):return (-999,0,0)
            other=a+d-x
            key=(q,h,g,u)
            hit=self.opportunity[key]
            total=self.spots[key]
            overall=self.opportunity[q,u]
            wins=self.opportunity[q,g,h,u,'hit']
            coeff=self.hints[q,g,other]+.2*self.hints[q,other]
            away=self.hints[q,g,x]+.2*self.hints[q,x]
            chance=(coeff+1)/(coeff+away+2)
            failed=self.losses[q,u];tried=self.tries[q,u]
            if target==0:
                value=(2*hit+overall*.25+wins+1.7*chance)/(total+3.5)
            elif target==1:
                value=(hit+wins+.6*chance)/(1+total)+.4*chance
            elif target==2:
                value=(hit+wins+overall*.15+.6*chance)/(1.1+total)+.18*chance
            else:
                value=(hit+overall*.2+1.25*chance)/(1.7+total)+.38*chance
            if explore==0:value+=.32/(tried+1)-steps*.025
            elif explore==1:value+=.21/(failed+1)-steps*.065
            elif explore==2:value+=.34/(failed+1)-steps*.012
            else:value=(value+.3/(failed+1))/(1+.31*steps)
            if self.swirl==u and self.anchor>0:value+=.55
            return value,-steps,-u
        pose,first,steps=max(choices,key=score)
        if pose//4 not in (a,d):return
        self.pending=3
        self.access+=1
        self.anchor-=1
        self.haven=None;self.pulse=0;self.commands=()
        if pose==s:
            self.swirl=None
            return (-9,9,1,-1).index(tile-p)
        if pose!=self.swirl:
            self.swirl=pose;self.anchor=4
        return first
    def execute(self,k,z,i,end,cell):
        if z[i]//4!=end//4 and self.variant2:
            move=self.approach(k,z,i,cell,end,self.variant2)
            if move is not None:return move
        return super().execute(k,z,i,end,cell)
    def plan(self,k,z,i,t,mode):
        self.variant2=mode//1000
        return super().plan(k,z,i,t,mode%1000)

