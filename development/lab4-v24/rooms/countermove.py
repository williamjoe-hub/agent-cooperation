from breach import Guard as Probe,Counter
from turn import Guard as Solo
class Guard(Probe):
    def __init__(self):
        super().__init__()
        self.ring=Counter();self.cross=Counter()
        self.fail=Counter();self.regroup=0
    def watch(self,k,z,i,act):
        a=self.old
        super().watch(k,z,i,act)
        self.regroup=max(0,self.regroup-1)
        if a is not None:
            if a[2+i]!=z[i+2]:
                self.ring.clear();self.cross.clear();self.fail.clear();self.regroup=0
            else:
                s,b=a[i],a[1-i]
                self.ring[s,b,act]+=1;self.cross[s//4,b//4,act]+=1
                if k.moves[s][act]//4!=z[i]//4:self.fail[s//4,b//4,act]+=1
    def act(self,k,z,i,end,c,mode):
        u=Solo.act(self,k,z,i,end,c,11)
        s,b,h,g=z[i],z[1-i],z[i+2],z[3-i]
        p=s//4;q=b//4
        if s//4==end//4 or u==5:return u
        if h==5 and min(z[4])>0 and min(z[4])<20 and self.touch<17:return u
        limit=(2,3,4,6)[mode%4]
        if mode<16:
            if self.regroup==0:
                v=self.probe(k,z,i,u,1)
                if v is not None:u=v
            if self.jam==0 and not self.wander and self.who is None:self.regroup=max(0,self.regroup)
        if u is None:return
        if self.ring[s,b,u]<limit and not (mode//4%2 and self.cross[p,q,u]>=limit*2):return u
        if mode//4%4==2:cost=(1,.2,.3,.3)
        elif mode//4%4==3:cost=(1,.5,.1,.2)
        elif mode//4%4==1:cost=(1,.2,.2,.05)
        else:cost=(1,.15,.12,.12)
        def rank(a):
            v=k.moves[s][a]
            w=v//4
            row=cost[0]*self.ring[s,b,a]+cost[1]*self.cross[p,q,a]+cost[2]*self.local[w]
            row+=cost[3]*(abs(w%9-end//4%9)+abs(w//9-end//36))
            row+=self.fail[p,q,a]*.16
            if w==p:row+=.75
            if w==q:row+=1.5 if self.stay>=3 else .6
            if a==u:row-=.20
            if v==s:row+=.2
            return row,a
        a=min(range(5),key=rank)
        if a!=u:
            self.regroup=3
            self.wander=()
        return a

