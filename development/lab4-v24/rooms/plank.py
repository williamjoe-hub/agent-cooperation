"""Use a divider slot while a teammate crosses the passage."""
from sweep import Guard as Sweep
from brigade24 import face,WALL,BITS
from robust import journeys
from collections import Counter

class Guard(Sweep):
    def __init__(self):
        super().__init__()
        self.cachegoal=None
        self.fork=0;self.serving=0;self.fills=0;self.entry=0
        self.stoves=Counter();self.score=0
        self.occupied=0;self.left=0;self.wedged=0;self.skip=0
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if q%9>=5:self.occupied+=1
        if q%9<=2:self.left+=1
        if self.skip:self.skip-=1
        if self.wedged:self.wedged-=1
        if q in(46,47,48,49) and p%9<=3 and self.jam:self.wedged=15
        if old is None:return
        if h!=old[i+2]:
            self.cachegoal=None
            c=face(old[i])
            if h==1 and old[i+2]==3 and c in k.pots:self.fills+=1
            if h==1 and old[i+2]==9 and c in k.goals:self.score+=1
            if h==3 and c in WALL:self.skip=20
    def limits(self,k,z,i,t,mode):
        cap,block=super().limits(k,z,i,t,48)
        v=mode%10
        q=z[1-i]//4;g=z[3-i]
        if v==2:cap=2
        if v==3:cap=3
        if v==4:cap=4
        if v==5:cap=3 if self.wedged or self.stay>=5 or q%9>=5 else 1
        if v==6:cap=2 if self.wedged or self.stay>=5 or q%9>=5 else 1
        if v==7:cap=3 if self.occupied>self.t*.8 or self.occupied<self.t*.28 else 1
        if v==8:cap=3 if self.stay>=7 or self.wedged else 1
        if v==9:cap=3 if self.cons>=18 else 1
        if self.skip and mode>=40:cap=0
        return cap,block
    def escape(self,k,z,i,mode):
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        p=s//4;q=b//4
        if self.hindered and q in (13,22,31,40,49) and p in (31,40,49)and q<p and face(b)==q+9:
            if p<49:return 1
            if p==49:return 3 if h==1 and min(z[4])>20 else 2
        if self.jam>=2 and abs(p-q)in (1,9) and face(b)==p and q not in (10,16,52):
            if (p,q)in ((49,48),(48,47)):return 2
            if (p,q)in ((48,49),(47,48)):return 3
            if p==49 and q==40:return 3
    def shelve(self,k,z,i,c,mode):
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        p=s//4;q=b//4;it=dict(z[5])
        if self.cachegoal:
            x=self.cachegoal
            if (h==3 and x in it)or(h==1 and x not in it):self.cachegoal=None
            else:
                choices=[(len(path),path[0])for a,path in journeys(k,s,q).get(x,()) if a//4==x-1]
                if choices:return min(choices)[1]
                self.cachegoal=None
        if h==3 and p%9<=3 and self.wedged and q in (46,47,48,49) and c in (6,32):
            threshold=(2,1,3,5,2)[mode//10%5]
            if self.jam>=threshold or self.local[p]>=threshold+2:
                choices=[(len(path),x,path[0]) for x in WALL if x not in it
                          for a,path in journeys(k,s,q).get(x,())if a//4==x-1]
                if choices:
                    dt,x,u=min(choices)
                    self.cachegoal=x;return u
        if mode>=40 and h==1 and c==9 and q==10 and self.stay>=5 and z[5]:
            choices=[(len(path),x,path[0]) for x in WALL if it.get(x)==3
                     for a,path in journeys(k,s,q).get(x,())if a//4==x-1]
            if choices:
                dt,x,u=min(choices)
                self.cachegoal=x;return u
    def act(self,k,z,i,end,c,mode):
        if self.mode>=10:
            u=self.shelve(k,z,i,c,self.mode)
            if u is not None:return u
        return super().act(k,z,i,end,c,29)
    def plan(self,k,z,i,t,mode):
        self.mode=mode
        return super().plan(k,z,i,t,mode)
    def bias(self,z,i,mode,c,w):
        return super().bias(z,i,48,c,w)

