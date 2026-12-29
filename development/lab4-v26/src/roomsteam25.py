"""Use blocked turns to pre-position equipment and clear occupied work aisles."""
from collections import Counter
from brigade24 import BITS,WALL,face
from robust import journeys
from tureen24 import retreat
from roomcascade25 import Planner as Cook

def pick(k,s,block,targets):
    best=min(((len(path)+penalty,cell,path[0])for cell,penalty in targets
              for pose,path in journeys(k,s,block).get(cell,())),default=None)
    if best:return best[1:]
def hop(k,s,q,cell):
    paths=journeys(k,s,q).get(cell,())
    if paths:return min(paths,key=lambda x:len(x[1]))[1][0]
def order(k,s,q,cells):
    for c in cells:
        a=hop(k,s,q,c)
        if a is not None:return c,a

class Traffic:
    def __init__(self,flags,style):
        self.flags=flags;self.style=style
        self.pause=0;self.stand=None;self.lease=0;self.idle=0;self.clear=0
        self.attempts=Counter();self.onion=0;self.oppose=Counter();self.clash=0
        self.stops=Counter();self.own=0;self.changes=0;self.ticks=0
        self.empty=0;self.labels=Counter();self.current=0;self.contact=0
    def watch(self,k,z,i,old):
        self.pause=max(0,self.pause-1)
        self.lease=max(0,self.lease-1)
        self.ticks+=1
        if not old:return
        j=1-i;s,b,h,g=z[i],z[j],z[2+i],z[2+j];p=s//4;q=b//4
        r=old[j]//4;u=old[i]//4
        if r!=q:self.oppose[r,q]+=1
        if q==10 and r!=q:self.contact+=1
        self.stops[p,q,h]+=1
        self.own=self.own+1 if old[i+2]==h else 0
        if old[i+2]!=h:
            self.stops.clear();self.contact=0
        if old[j+2]!=g:self.changes+=1
        self.empty=self.empty+1 if h==1 and min(z[4])>20 else 0
        if self.stand:
            anchor,group,task,target=self.stand
            away=q!=anchor
            if group==1:away=q%9>=4 or min(z[4])<=20
            self.clear=self.clear+1 if away else 0
            if not self.lease or self.clear>=(3 if group==1 else 2):
                self.stand=None;self.idle=0
                self.pause=max(self.pause,6)
    def source(self,k,z,i,t,cook):
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4
        if h!=1 or min(ps)<=20 or q!=10:return
        if self.own<12:return
        if it and cook.reader.still>=4:
            choices=[(c,0)for c,y in it.items()if c in BITS and y==3]
            step=pick(k,s,q,choices)
            if step:
                cook.reserve=19
                if step[1]==5:cook.pickup=True
                return step[1]
        if self.flags&2 and self.contact>=2 and g==3 and self.own>=16 and cook.reader.still<=12:
            if self.oppose[10,11]>=self.oppose[10,19]:
                if p==19:
                    if self.style//5%2==0 and s==76:return 3
                    return 0
                return retreat(k,s,q,79)
            if p==11:
                if s==47:return 2
                return 3
            return retreat(k,s,q,46)
        if not self.flags&1 or t<45 or cook.reader.still<6:return
        minimum=(23,32,19,39,52)[self.style%5]
        if self.own<minimum or self.attempts[1]>=2 or len(it)>=5:return
        if self.contact>=3 and self.style<5:return
        return self.begin(k,z,i,t,1,'stage',61,89,cook)
    def create(self,k,z,i,t,cook):
        s,b,h,g,ps,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4
        if self.pause or t<=12:return
        stationary=cook.reader.still
        if self.flags&3 and h==1 and q==10:
            u=self.source(k,z,i,t,cook)
            if u is not None:return u
        if self.own<12 or stationary<4:return
        n=self.style%5
        if self.flags&4 and h==1 and q==52 and min(ps)<=20:
            if self.own<(17,24,14,29,37)[n]:return
            return self.begin(k,z,i,t,4,'space',None,42,cook)
        if self.flags&8 and h==9 and q==16 and 9 not in it.values():
            if self.own<(19,27,14,36,47)[n]:return
            if len(it)>6:return
            goals=[(x,cost)for x,cost in ((26,0),(35,2),(44,3),(53,4),(14,6))if x not in it]
            job=pick(k,s,q,goals)
            if job:return self.begin(k,z,i,t,8,'serve',job[0],25,cook)
        if self.flags&16 and h==3 and q in(47,48,49,50)and p%9<=2:
            if self.own<(22,30,16,42,54)[n]:return
            return self.begin(k,z,i,t,16,'supply',40,38,cook)
        if self.flags&32 and q in (15,31,33)and h in(3,5):
            if self.own<(19,29,14,39,48)[n]:return
            if h==3 and min(ps)<=20:
                jobs=[(x,j)for j,x in enumerate((26,35,44,53,41,23,14,57,59,60))if x not in it]
                step=pick(k,s,q,jobs)
                if step:return self.begin(k,z,i,t,32,'unload',step[0],28,cook)
            return self.begin(k,z,i,t,32,'space2',None,23,cook)
        if self.flags&64 and q in(13,22,31,40,49,50,47,48,38,15,33):
            if self.own<(38,48,28,55,69)[n]:return
            if h in (3,5):
                goals=[(x,3 if x in BITS else 0)for x in k.counters if x not in it]
                task=pick(k,s,q,goals)
                if task:return self.begin(k,z,i,t,64,'unload',task[0],23,cook)
            if h==1:
                goals=[(x,0)for x,w in it.items()if w in(3,5,9)]
                goals.extend([(9,1),(61,2)])
                task=pick(k,s,q,goals)
                if task:return self.begin(k,z,i,t,64,'collect',task[0],18,cook)
    def begin(self,k,z,i,t,group,task,target,lifetime,cook):
        q=z[1-i]//4
        self.stand=q,group,task,target
        self.current=group;self.lease=lifetime;self.idle=0;self.clear=0
        self.attempts[group]+=1
        cook.plans=None;cook.pulse=0;cook.commands=();cook.haven=None
        return self.process(k,z,i,t,cook)
    def process(self,k,z,i,t,cook):
        if self.stand is None:return
        q0,kind,stage,dest=self.stand
        s,b,h,g,ps,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
        p=s//4;q=b//4
        style=self.style%5
        def change(task,target=None):
            self.stand=q0,kind,task,target
            self.idle=0
            return self.process(k,z,i,t,cook)
        def visit(pose,length):
            if pose!=s:return retreat(k,s,q,pose)
            self.idle+=1
            if self.idle<=length:return 4
        if stage=='stage':
            if h==1:return hop(k,s,q,61)
            if h==5:
                cells=((1,2,41,44),(41,1,2,44),(2,1,41,44),(44,41,1,2),(58,41,1,2))[style]
                job=order(k,s,q,[x for x in cells if x not in it])
                if job:return change('deposit',job[0])
        if stage=='deposit':
            if h==5 and dest not in it:return hop(k,s,q,dest)
            if h==1:return change('signal')
        if stage=='signal'and h==1:
            goal=96 if q in (38,47)and self.style<5 else 132
            if q==10 and self.lease<22:goal=135
            return retreat(k,s,q,goal)
        if stage=='space':
            if h!=1:return
            if g in(3,5,9):
                route=(194,160,118,132,205)if self.style<5 else (160,194,82,205,127)
                goal=route[(self.attempts[kind]-1)%len(route)]
                u=visit(goal,4)
                if u is not None:return u
            return change('resupply')
        if stage=='resupply':
            if h!=1:return
            tasks=[(x,0)for x,y in it.items()if y in(3,5,9)]
            task=pick(k,s,q,tasks)
            if task:return change('collect',task[0])
            if max(ps)>20 or self.attempts[kind]>=2:return change('collect',9)
        if stage=='collect':
            if h==1 and (dest in(9,61)or dest in it):
                if dest in BITS:cook.reserve=17;cook.pickup=True
                return hop(k,s,q,dest)
        if stage=='serve':
            if h==9 and dest not in it:return hop(k,s,q,dest)
            if h==1:return change('spare')
        if stage=='spare':
            if h==1:return hop(k,s,q,61)
            if h==5 and s//4==52:
                self.idle+=1
                if self.idle<=2:return 4
        if stage=='supply':
            if h!=3:return
            u=visit(dest,6)
            if u is not None:return u
            shelves=[x for x in(30,21,12,39)if it.get(x)==3]
            if shelves:
                shelf=shelves[0]
                choices=[(x,0)for x in (36,27,18,45,55,56,57)if x not in it]
                task=pick(k,s,q,choices)
                if task:return change('replace',(task[0],shelf))
        if stage=='replace':
            drop,take=dest
            if h==3 and drop not in it:return hop(k,s,q,drop)
            if h==1 and take in it:
                cook.reserve=18;cook.pickup=True
                return hop(k,s,q,take)
            if h==3:return visit(40,6)
        if stage=='unload' and h!=1 and dest not in it:return hop(k,s,q,dest)
        if stage=='space2':
            if h==3:return visit(40,7)
            return visit(209,5)
    def action(self,k,z,i,t,cook):
        if self.stand:
            u=self.process(k,z,i,t,cook)
        else:
            u=self.create(k,z,i,t,cook)
        if u is not None:
            self.labels[self.current]+=1
            return u
        if self.stand:self.stand=None;self.pause=12;cook.plans=None

class Planner(Cook):
    def __init__(self,opt):
        super().__init__(opt%10000)
        self.tune=Traffic(opt//10000%1000,opt//10000000)
    def watch(self,k,z,i,last):
        self.tune.watch(k,z,i,self.reader.old)
        super().watch(k,z,i,last)
    def act(self,k,z,i,t):
        u=self.tune.action(k,z,i,t,self)
        if u is not None:return u
        return super().act(k,z,i,t)

