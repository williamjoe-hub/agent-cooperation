"""Make a productive hand change when a cook occupies the only passage."""
from pinch import Guard as Access
from robust import journeys
from brigade24 import WALL,face
from oxygen import accessible

class Guard(Access):
    def __init__(self):
        super().__init__()
        self.change=None;self.patience=0;self.retry=0;self.surprise=0
        self.count=0;self.free_route=0
    def watch(self,k,z,i,last):
        super().watch(k,z,i,last)
        self.retry=max(0,self.retry-1)
        self.patience=max(0,self.patience-1)
        if self.change:
            q,cell,h,phase=self.change
            if not self.patience:self.change=None
            elif h!=z[i+2]and phase=='interact':
                if h==1:self.change=None
                elif q==z[1-i]//4 and self.surprise:
                    self.change=q,cell,h,'wait'
                else:self.change=None
            elif q!=z[1-i]//4:self.change=None
            elif phase=='wait':
                self.surprise-=1
                if self.surprise<=0:self.change=None
    def unsettle(self,k,z,i,t,v):
        s,b,h,g,pots,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4
        if self.change:
            place,cell,own,phase=self.change
            if phase=='wait':
                items=accessible(k,s,q)
                if not items:return
                best=min(items,key=lambda el:(self.visit[q,g,el[0]],el[2],self.local[el[0]//4]))
                self.plans=None
                return best[1]
            choices=journeys(k,s,q).get(cell,())
            if not choices:self.change=None;return
            self.plans=None
            return min(choices,key=lambda x:len(x[1]))[1][0]
        if self.retry or t<18:return
        threshold=(21,29,37,47,62)[v%5]
        if self.reader.hand<threshold:return
        narrow=q in(13,22,31,40,46,47,48,49,50)
        if v<5 and not narrow:return
        if v>=20 and not narrow and q not in(10,15,16,52):return
        stuck=self.rep[p,q]
        if self.reader.still<5 and stuck<7:return
        if h==1 and v<10:return
        if len(it)>=7 and h!=1:return
        choices=[]
        if h!=1:
            for x in k.counters:
                if x in it:continue
                for pose,path in journeys(k,s,q).get(x,()):
                    width=len(path)
                    rank=width
                    if h==3 and x in WALL and p%9<=2 and pose//4==x-1:
                        rank-=6 if v<20 else 1.5
                    if h!=3 and x in WALL:rank+=3
                    if pose//4==p and self.reader.clash and not narrow:rank+=1
                    choices.append((rank,width,x))
        else:
            targets=set(it)|{9,61}
            for x in targets:
                for pose,path in journeys(k,s,q).get(x,()):
                    width=len(path);rank=width
                    if x in it and it[x]==9:rank-=6
                    if x==9 and min(pots)>20 or x==61 and min(pots)<=20:rank-=2
                    choices.append((rank,width,x))
        if not choices:return
        _,n,x=min(choices)
        if n>12 or n>t-10:return
        self.change=q,x,h,'interact'
        self.patience=20;self.retry=42;self.count+=1
        self.surprise=(0,6,11,7,7)[v//5%5]
        self.haven=None;self.pulse=0;self.commands=()
        return self.unsettle(k,z,i,t,v)
    def plan(self,k,z,i,t,mode):
        v=mode//100000
        if v:
            u=self.unsettle(k,z,i,t,v)
            if u is not None:return u
        return super().plan(k,z,i,t,mode%100000)

