"""Check last-resort behavior after repeated access failures."""
from restore import Guard as Previous
from brigade24 import WALL,face
from lane24 import walk_to
from robust import journeys
from collections import Counter

MOVES={(46,47):(0,2,1),(47,48):(0,1),(48,49):(3,0,1),
       (49,48):(0,1),(50,49):(2,0,1),(49,40):(2,3)}
class Guard(Previous):
    def __init__(self):
        super().__init__()
        self.detour=()
        self.pause=self.takeout=self.loss=0
        self.credit=Counter();self.witness=Counter();self.retreat=0
        self.off=0;self.site=None;self.goal=None;self.age=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        if self.pause:self.pause-=1
        if self.retreat:self.retreat-=1
        if self.off:self.off-=1
        if old is None:return
        self.age+=1
        if old[i+2]!=z[i+2]:
            self.takeout=int(z[i+2]==3 and face(old[i])in WALL and old[i]//4%9<=2)
            self.detour=();self.pause=self.retreat=0;self.credit.clear();self.witness.clear()
            self.site=self.goal=None;self.off=0
        self.witness[z[i]//4,z[1-i]//4]+=1
        if self.site is not None and (z[1-i]//4!=self.site or z[i]//4==self.goal or not self.retreat):
            self.goal=self.site=None
    def hands(self,k,z,i,cell):
        s,b,h=z[i],z[1-i],z[2+i]
        p=s//4;q=b//4
        if cell==9 and h==1 and q==10 and self.reader.still>=5 and z[5]:
            choices=[(len(path),x,path[0])for x,v in z[5]if x in WALL and v==3
                for pose,path in journeys(k,s,q).get(x,())if pose//4==x-1]
            if choices:return min(choices)[2]
        if self.takeout and h==3 and p%9<=2 and cell in WALL:
            choices=[(len(path),x,path[0])for x in k.pots if z[4][int(x==32)]>20
                for pose,path in journeys(k,s,-1).get(x,())]
            if choices:return min(choices)[2]
        if self.detour:
            u=self.detour[0];self.detour=self.detour[1:]
            return u
        if self.pause:return
        if self.reader.clash<3 and self.witness[p,q]<=5:return
        path=MOVES.get((p,q))
        if path is None or self.credit[p,q]>=3:return
        self.credit[p,q]+=1
        self.pause=4;self.detour=path[1:]
        return path[0]
    def safety(self,k,z,i,cell):
        v=self.mode%10
        s,b,h,g=z[i],z[1-i],z[2+i],z[3-i]
        p=s//4;q=b//4
        if self.goal is not None:
            u=walk_to(k,s,self.goal,q)
            if u is not None:return u
            self.goal=self.site=None
        limit=(1000,21,34,48,29,24,31,26,38,50)[v]
        if self.reader.hand<limit or self.reader.still<4 or self.retreat:return
        waypoints=None
        if cell==61 and q==52:
            if v>=4 and max(z[4])<=20:waypoints=(10,31,28,13)
            else:waypoints=(31,28,40,13,10)
        if cell==17 and q==16:
            waypoints=(31,40,13,10,52)
        if cell==6 and q==15:waypoints=(31,40,13,10,52)
        if cell==9 and q==10:waypoints=(31,52,40,13,16)
        if v>=7 and q in (47,48,49)and p%9<4:waypoints=(20,10,19,29)
        if waypoints is None:return
        ix=self.credit[q]%len(waypoints)
        self.credit[q]+=1
        self.retreat=19
        dest=waypoints[ix]
        u=walk_to(k,s,dest,q)
        if u is not None:
            self.site=q;self.goal=dest;return u
    def execute(self,k,z,i,end,cell):
        if z[i]//4!=end//4:
            u=self.safety(k,z,i,cell)
            if u is not None:return u
            u=self.hands(k,z,i,cell)
            if u is not None:return u
        return super().execute(k,z,i,end,cell)
    def plan(self,k,z,i,t,mode):
        self.mode=mode
        variant=mode//10
        if variant==1:a=24
        elif variant==2:a=8
        elif variant==3:a=32 if self.loads else 24
        elif variant==4:a=8 if self.loads else 48
        else:a=48
        return super().plan(k,z,i,t,a)
