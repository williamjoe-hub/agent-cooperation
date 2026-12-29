"""Use estimated near-term help on the next pot and the serving route."""
from sweep import Guard as Sweep
from brigade24 import face,BITS,WALL
from robust import journeys

class Guard(Sweep):
    def __init__(self):
        super().__init__()
        self.recent=0;self.recentplate=0;self.tag=None;self.planfill=0
        self.bay=0;self.onions=0;self.cooking=0
        self.lost=0;self.trouble=0;self.selfish=0
        self.assistant=0;self.escort=0;self.cycle=0
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        if z[1-i]//4%9>=5:self.bay+=1
        if old is None:return
        self.recent=max(0,self.recent-1)
        self.recentplate=max(0,self.recentplate-1)
        self.selfish=max(0,self.selfish-1)
        self.escort=max(0,self.escort-1)
        j=i^1
        if old[j+2]!=z[j+2]:
            c=face(old[j])
            if c in k.pots and old[j+2]==3:self.recent=45
            if c in k.pots and old[j+2]==5:self.recentplate=80
            if c==9:self.onions+=1
        if z[i+2]!=old[i+2]:self.escort=0
        if z[j+2]!=old[j+2] and z[j+2]in (3,5):self.plans=None
        if z[j+2]==3:self.cooking+=1
        if self.locked>=5 and z[j+2]==3:self.trouble+=1
    def limits(self,k,z,i,t,mode):
        cap,block=super().limits(k,z,i,t,48)
        q=z[1-i]//4
        v=mode%8
        if v==1 and self.recent>0:cap=0
        if v==2 and (self.loads>=2 or self.recent>32):cap=0
        if v==3 and (self.loads>=3 or self.trouble>9):cap=0
        if v==4 and (self.trouble>16 or self.t>=38 and self.cooking>self.t*.38 and self.loads):cap=0
        if v==5 and (self.cons>40 or self.recentplate) and self.bay>=.7*self.t:cap=2
        if v==6 and self.t>25 and self.bay>=self.t*.75 and self.recentplate:cap=3
        if v==7 and self.t>30 and self.bay>=self.t*.8 and not self.recent:cap=3
        return cap,block
    def bias(self,z,i,mode,c,w):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        p,q=ps
        variant=mode//8%5
        score=super().bias(z,i,48,c,w)
        if h==1 and min(ps)<=20:
            plate=g==5 and b//4%9>=5 and self.cons<24
            if variant==1:
                if not self.drain and (self.recent or self.loads>=2) and c!=61:score+=12
            if variant==2:
                if plate and self.plates>0 and c==61 and max(ps)>20:score+=30
            if variant==3:
                if plate and self.plates>0 and c==61 and max(ps)>20:score+=26
                elif not self.drain and not plate and (self.recent or self.loads>=2) and c!=61:score+=8
            if variant==4:
                if plate and c==61 and max(ps)>20:score+=18
                elif not self.drain and not plate and c!=61:score+=8
        if h==3 and g==3 and self.recent and variant in(1,3):
            if c in (6,32) and ps[int(c==32)]==21 and b//4 in (31,15,33):score+=7
        return score
    def anticipate(self,k,z,i,t,mode):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
        if min(ps)!=21 or not self.recent or g!=3 or self.cons>=16 or self.stay>=3:return
        if self.loads<2 and self.stay:return
        if h not in (1,5):return
        c=32 if ps[1]==21 else 6
        steps=k.dist[c][b]
        if not self.escort:
            if steps>4 or steps>k.dist[61][s]+2:return
            if self.t<30:return
            self.escort=7
        if h==5:
            if steps<=3:return 4
            return
        target=61
        if s//4==52 and s%4==1 and steps>1:return 4
        return k.first[target][s]
    def plan(self,k,z,i,t,mode):
        if mode>=40:
            a=self.anticipate(k,z,i,t,mode)
            if a is not None:return a
        return super().plan(k,z,i,t,mode)

