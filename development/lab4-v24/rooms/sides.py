"""Compare coordinated sidesteps and shelf recovery in the public layout."""
from sweep import Guard as Sweep, journeys
from brigade24 import face,WALL
from collections import Counter
class Guard(Sweep):
    def __init__(self):
        super().__init__()
        self.detour=()
        self.pause=0;self.ease=Counter();self.takeout=0;self.entry=None
    def watch(self,k,z,i,act):
        old=self.old
        super().watch(k,z,i,act)
        if self.pause:self.pause-=1
        if self.takeout:self.takeout-=1
        if old and old[2+i]!=z[2+i]:
            self.detour=();self.pause=0;self.ease.clear()
            if self.entry and z[i+2]==3:self.takeout=17
            else:self.takeout=0
            self.entry=None
    def limits(self,k,z,i,t,mode):
        cap,block=super().limits(k,z,i,t,48)
        if self.takeout:cap=0
        return cap,block
    def dance(self,k,z,i,c,mode):
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if self.detour:
            u=self.detour[0]
            self.detour=self.detour[1:]
            return u
        if self.pause:return
        limit=(1,2,3,4)[mode%4]
        if self.jam<limit and self.drift[p,q]<=limit+2:return
        routes=None
        if mode//4%4==0:
            routes={(46,47):(0,2,1),(47,48):(0,1),(48,49):(3,0,1),
                    (49,48):(0,1),(50,49):(2,0,1),(49,40):(2,3)}
        if mode//4%4==1:
            routes={(46,47):(0,2,1),(47,48):(0,1),(48,49):(3,0,1),
                    (49,48):(2,2,0),(50,49):(2,0,1),(49,40):(2,3)}
        if mode//4%4==2:
            routes={(46,47):(0,2,1),(47,48):(0,1),(48,49):(0,2),
                    (49,48):(0,1),(50,49):(2,0,1),(49,40):(3,2)}
        if mode//4%4==3:
            routes={(46,47):(0,2,1),(47,48):(0,3,1),(48,49):(1,2),
                    (49,48):(0,1),(50,49):(2,0,1),(49,40):(3,2)}
        path=routes.get((p,q))
        if path is None:return
        key=(p,q)
        times=self.ease[key]
        if times>=3:return
        self.ease[key]+=1
        self.pause=4
        self.detour=path[1:]
        return path[0]
    def act(self,k,z,i,end,c,mode):
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if p==end//4:return super().act(k,z,i,end,c,29)
        if self.mode//16%2 and h==1 and c==9 and q==10 and self.stay>=5 and z[5]:
            choices=[(len(path),x,path[0])for x,v in z[5]if x in WALL and v==3
                     for pose,path in journeys(k,s,q).get(x,())]
            if choices:
                self.entry=1
                return min(choices)[2]
        u=self.dance(k,z,i,c,self.mode)
        return super().act(k,z,i,end,c,29)if u is None else u
    def plan(self,k,z,i,t,mode):
        self.mode=mode
        return super().plan(k,z,i,t,24 if mode>=32 else 48)

