"""Recovery after a partner is stranded in front of a station."""
from roomsteam25 import Planner as Previous,Traffic as OldTraffic,pick,hop
from brigade24 import face,BITS,WALL,SERVICE
from tureen24 import retreat
class Traffic(OldTraffic):
    def __init__(self,flags,style):
        super().__init__(flags,style)
        self.handoff=0;self.returning=0;self.fixed=0;self.spare=0
        self.confused=0;self.forgot=None;self.inaccessible=0
    def watch(self,k,z,i,old):
        super().watch(k,z,i,old)
        if old is None:return
        j=1-i;b,g,h=z[j],z[j+2],z[i+2];q=b//4
        self.returning=max(0,self.returning-1)
        self.handoff=max(0,self.handoff-1)
        self.inaccessible=max(0,self.inaccessible-1)
        if self.stand and self.stand[1]==1 and self.stand[2]=='signal'and q not in(10,11,19):
            self.lease=max(17,self.lease)
        if old[2+j]!=g:
            bucket=face(old[j])
            if g==9 and old[2+j]==1 or g==1 and old[2+j]==9 and bucket!=17:
                self.confused+=1
                self.forgot=bucket
                if self.confused>=3:self.inaccessible=28
        if old[2+i]==9 and h==1 and face(old[i])!=17:
            self.returning=(33,56,17,48,65)[self.style%5]
            self.handoff=95
            self.spare=face(old[i])
        if self.returning and q!=16:
            self.returning=0
    def source(self,k,z,i,t,cook):
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4
        if h!=1 or min(ps)<=20 or q!=10:return
        if self.style//5%2 and it and cook.reader.still>=4:
            step=pick(k,s,q,[(c,0)for c,y in it.items()if c in BITS and y==3])
            if step:
                cook.reserve=19
                if step[1]==5:cook.pickup=True
                return step[1]
        if self.flags&2 and self.contact>=2 and g==3 and self.own>=16 and cook.reader.still<=6:
            if self.oppose[10,11]>=self.oppose[10,19]:
                if p==19:return 3 if s==76 else 0
                return retreat(k,s,q,79)
            if p==11:return 2 if s==47 else 3
            return retreat(k,s,q,46)
        if not self.flags&1 or t<42 or cook.reader.still<6:return
        if self.own<(15,22,32,41,52)[self.style%5] or self.attempts[1]>=3 or len(it)>=6:return
        if self.contact>=4 and self.own<35:return
        return self.begin(k,z,i,t,1,'stage',61,130,cook)
    def process(self,k,z,i,t,cook):
        if self.stand is None:return
        q0,kind,stage,dest=self.stand
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5]);q=b//4
        if kind==1:
            if stage=='stage'and h==5:
                pref=(1,2,45,57,18,27,36,39,30,21,12,4,44,41,23)if self.style//10%2==0 else (41,44,58,23,1,2,45,57,18,27,36,39,30,21,12,4)
                offset=self.attempts[1]-1
                for cell in pref[offset:]:
                    if cell not in it:
                        u=hop(k,s,q,cell)
                        if u is not None:
                            self.stand=q0,kind,'deposit',cell
                            return u
            if stage=='signal'and h==1:
                if q%9<=2:
                    goal=96 if q in(38,47)else 132
                    if self.style//20%2 and q==10:goal=135
                    return retreat(k,s,q,goal)
                self.clear+=1
        if kind==8 and stage=='spare':
            mode=self.style%5
            if h==1 and mode in (0,1,2):
                target=9 if mode==0 else 61
                return hop(k,s,q,target)
            if h==5 and mode==1:
                for cell in(41,44,23,53,35,14,59):
                    if cell not in it:
                        u=hop(k,s,q,cell)
                        if u is not None:
                            self.stand=q0,kind,'unload',cell
                            return u
            if mode>=3:return
        return super().process(k,z,i,t,cook)
    def frame(self,z):
        if self.inaccessible or self.returning:
            return (*z[:5],tuple((x,y)for x,y in z[5]if not(y==9 and (self.inaccessible and x==self.forgot or self.returning and x==self.spare))))
        return z
class Planner(Previous):
    def __init__(self,opt):
        super().__init__(opt%10000)
        self.tune=Traffic(127,opt//10000%100)
    def act(self,k,z,i,t):
        u=self.tune.action(k,z,i,t,self)
        if u is not None:return u
        status=self.assistant(k,z,i,t)
        if status!=self.status and z[i+2]==1:self.plans=None
        self.status=status
        return self.plan(k,self.tune.frame(z),i,t)

