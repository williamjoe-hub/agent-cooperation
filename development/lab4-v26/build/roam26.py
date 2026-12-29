"""Connected layouts. Rollout estimates use the actual facing geometry of each supply route."""
import numpy as np
from functools import lru_cache
from option25 import paths,FAR
from atrium25 import Canto,degree
@lru_cache(2048)
def loop(k,s):
    u=paths(k,s)
    o,p=k.onions[0],k.plates[0]
    f=paths(k,u[o].end)
    g=paths(k,u[p].end)
    result=[]
    for c in k.pots:
        take=f[c];plate=g[c]
        result.append((take.d,paths(k,take.end)[o].d,plate.d,paths(k,plate.end)[k.goals[0]].d,
                       take.d+u[o].d,plate.d+u[p].d))
    return tuple(result)
class Roam(Canto):
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        self.oldpos=[-1,-1];self.bounce=[0,0]
        self.slow=self.charge=self.deliver=self.narrow=0
    def note(self,z,a,t):
        k=self.k;i=self.i
        x=self.prev
        super().note(z,a,t)
        for b in (0,1):
            j=i^b
            u=x[j]//4;v=z[j]//4
            self.bounce[b]=min(12,self.bounce[b]+3)if self.oldpos[b]==v and v!=u else max(0,self.bounce[b]-1)
            self.oldpos[b]=u
        self.slow=self.slow+1 if min(z[4])==0 else 0
        self.charge=min(120,self.charge+1);self.deliver=min(120,self.deliver+1)
        for j in (0,1):
            if z[j+2]==9 and x[j+2]==5:self.charge=0
            if x[j+2]==9 and z[j+2]==1:
                c=x[j]//4+(-k.w,k.w,1,-1)[x[j]%4]
                if c in k.goals:self.deliver=0
        self.narrow=self.narrow+1 if degree(k,z[i]//4)<=2 else 0
    def features(self,z,t):
        core,h=super().features(z,t)
        k=self.k;i=self.i
        j=i^1;s=z[i];q=z[j];a=s//4;b=q//4
        h0=z[2+i];h1=z[2+j]
        cells=(k.onions[0],k.plates[0],k.goals[0],*k.pots)
        v0,v1=z[4];hot=min(v0,v1)
        f=[];nearcost=due=100;resolve=False
        if h1==1:ask=1 if hot<=10 and h0!=5 else 0
        elif h1==9:ask=2
        elif h1==3:ask=4 if v1>20 and (v0<=20 or v1<v0)else 3
        else:ask=4 if v1<v0 else 3
        own=paths(k,s);r=paths(k,q)
        avoid=paths(k,s,b);other=paths(k,q,a)
        front=k.moves[q][r[cells[ask]].first]//4
        costs=[];cycles=[];serves=[]
        here=loop(k,s);there=loop(k,q)
        for n,c in enumerate(k.pots):
            timer=z[4][n]
            inbound,back,plate,goal,food0,pick=here[n]
            food1,grab2=there[n][-2:]
            cost=inbound+back;cycle=cost*3+plate+goal;costs.append(cost);cycles.append(cycle);serves.append(plate+goal)
            left=max(0,timer-20)
            on0=own[c].d if h0==3 else food0
            on1=r[c].d if h1==3 else food1
            mine=own[c].d if h0==5 else pick
            theirs=r[c].d if h1==5 else grab2
            serve=max(timer+1,mine)+goal
            if timer<=20:due=min(serve,due)
            else:nearcost=min(on0+(left-1)*cost+goal+20,nearcost)
            f.extend((inbound*.075,back*.075,plate*.075,goal*.075,cost*.04,cycle*.014,pick*.047,grab2*.047,food0*.047,food1*.047,
                on0<on1,mine<theirs,mine<=timer+1,theirs<=timer+1))
            f.extend(min(16,max(-16,v))*.06 for v in (mine-timer,theirs-timer,on0-on1,mine-theirs))
            f.extend((h0==3 and left==1,h1==3 and left==1,h0==5 and timer<=6,h1==5 and timer<=6,
                      timer<=20 and serve<=400-t,timer>20 and on0+(left-1)*cost+goal+20<=400-t,timer==0))
        for n,c in enumerate(cells):
            d=own[c];e=r[c];me=k.moves[s][d.first]//4;you=k.moves[q][e.first]//4
            dd=avoid.get(c,FAR);ee=other.get(c,FAR)
            f.extend((dd.d>=90,ee.d>=90,min(8,dd.d-d.d)*.12,min(8,ee.d-e.d)*.12,d.end//4==e.end//4,me==b,you==a,me==you,me==front,
                      ask==n,degree(k,d.end//4)*.25,degree(k,e.end//4)*.25))
            if you==a and n==ask:resolve=True
            if n>=3 and h[n]>-10:
                if h0==3:h[n]+=.056*(min(cycles)-cycles[n-3])
                if h0==5:h[n]+=.093*(min(serves)-serves[n-3])
        for u,v in enumerate(k.moves[s][:4]):
            w=v//4
            f.extend((w==front,w==self.oldpos[0],w==self.oldpos[1],degree(k,w)>2,degree(k,w)==1))
            if h[14+u]>-20:
                if degree(k,w)>2 and resolve:h[14+u]+=.56
                if w==front:h[14+u]-=.54
        f.extend((resolve,(costs[0]-costs[1])*.06,(cycles[0]-cycles[1])*.023,self.bounce[0]*.08,self.bounce[1]*.08,
                  min(20,self.narrow)*.05,min(20,self.slow)*.05,self.charge*.012,self.deliver*.012,self.deliver>=48,
                  nearcost<100 and nearcost<=400-t,due<100 and due<=400-t,due<nearcost,degree(k,a)<=2 and degree(k,b)<=2))
        return np.concatenate((core,np.asarray(f,'f'))),h

