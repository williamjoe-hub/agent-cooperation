"""A legal inventory change as a last resort after a prolonged deadlock."""
from oxygen import Guard as Explorer
from robust import journeys
from brigade24 import WALL,face
from tureen24 import retreat

class Guard(Explorer):
    def __init__(self):
        super().__init__()
        self.relay=None
        self.decision=0;self.cooldown=0;self.progress=0;self.sales=0
        self.time_since_sale=0;self.fever=0;self.relief=0
    def watch(self,k,z,i,last):
        old=self.reader.old
        super().watch(k,z,i,last)
        self.cooldown=max(0,self.cooldown-1)
        self.time_since_sale+=1
        if old is None:return
        for j in (0,1):
            if old[j+2]==9 and z[j+2]==1 and face(old[j])in k.goals:
                self.sales+=1
                self.time_since_sale=0
        if self.relay is not None:
            self.decision-=1
            q=z[1-i]//4
            if self.decision<=0 or self.relay[0]!=q:
                self.relay=None
    def interact(self,k,s,block,targets):
        choices=[]
        for x in targets:
            for pose,path in journeys(k,s,block).get(x,()):
                choices.append((len(path),x,path[0]))
        if choices:return min(choices)[2]
    def relief_task(self,k,z,i,t,flag):
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
        q=b//4;p=s//4
        if self.relay is not None:
            location,task,target=self.relay
            if task=='drop':
                if h!=1:
                    cells=[x for x in k.counters if x not in it and x not in WALL]
                    return self.interact(k,s,q,cells)
                self.relay=None
            elif task=='switch':
                if h==1:
                    sources=[x for x,v in it.items() if v==target]
                    sources.append(61 if target==5 else 9)
                    return self.interact(k,s,q,sources)
                if h==target:
                    if self.decision>12 and flag>=3:
                        pose=82 if q==10 else 124
                        if s!=pose:
                            u=retreat(k,s,q,pose)
                            if u is not None:return u
                    if h==3 and max(ps)>20 or h==5 and min(ps)<=20:
                        self.relay=None
                    else:
                        cells=[x for x in k.counters if x not in it and x not in WALL]
                        return self.interact(k,s,q,cells)
                self.relay=None
        if self.cooldown or t<22:return
        wait=(999,35,57,40,66,33,45,75,42,60)[flag%10]
        if self.reader.hand<wait:return
        if self.reader.still<6 and self.rep[p,q]<6:return
        if q==10 and h==1 and min(ps)>20:
            self.relay=(q,'switch',5)
        elif q==52 and h==1 and min(ps)<=20:
            self.relay=(q,'switch',3)
        elif q==16 and h==9 and flag in(1,3,4,5,6,7,9):
            self.relay=(q,'drop',9)
        elif q==15 and h in(3,5) and flag in(2,4,5,7,8,9):
            self.relay=(q,'drop',h)
        else:return
        self.decision=27 if flag<6 else 38
        self.cooldown=48
        self.relief+=1
        self.plans=None
        return self.relief_task(k,z,i,t,flag)
    def plan(self,k,z,i,t,mode):
        flag=mode//100%10
        if flag:
            move=self.relief_task(k,z,i,t,flag)
            if move is not None:return move
        return super().plan(k,z,i,t,mode%100)

