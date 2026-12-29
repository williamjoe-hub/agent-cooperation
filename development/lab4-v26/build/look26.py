"""A task policy with a six-step route forecast. All statistics belong to one round."""
from math import exp
import numpy as np
from option25 import closest,paths,FAR
from atrium25 import Canto,degree
from traffic26 import Forecast

class Foresee:
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        self.past=[-1,-1];self.turns=[0,0];self.bump=[0,0];self.lastgoal=[-1,-1]
        self.laps=[0,0];self.taken=[[0]*4 for _ in (0,1)];self.due=[0,0];self.clock=[0,0];self.leg=[0,0]
        self.trend26=[[0.]*4 for _ in (0,1)];self.drift=[[0.]*5 for _ in (0,1)]
        self.speed=[0.,0.];self.idle=[0.,0.];self.express=[0.,0.]
    def note(self,z,a,t):
        x=self.prev
        super().note(z,a,t)
        k=self.k;i=self.i
        for r in (0,1):
            j=i^r;s=x[j];q=z[j];h=x[j+2];u=z[j+2];c=s//4+(-k.w,k.w,1,-1)[s%4]
            b=(1,3,5,9).index(h)
            change=h!=u;moved=s//4!=q//4
            hit=not moved and k.moves[s][q%4]//4==z[j^1]//4
            back=moved and self.past[r]==q//4
            if moved:self.past[r]=s//4
            self.turns[r]=min(15,self.turns[r]+4) if back else max(0,self.turns[r]-1)
            self.bump[r]=min(12,self.bump[r]+3) if hit else max(0,self.bump[r]-1)
            self.idle[r]=.91*self.idle[r]+.09*(not moved and not change)
            self.speed[r]=.94*self.speed[r]+.06*moved
            self.express[r]=.86*self.express[r]+.14*(change or moved and s%4==q%4)
            if change:self.drift[r]=[0.]*5
            elif s==q:self.drift[r]=[.72*w for w in self.drift[r]]
            else:self.drift[r]=[.72*v+max(-1,min(1,a-b))for v,a,b in zip(self.drift[r],closest(k,s),closest(k,q))]
            self.leg[r]+=1;self.clock[r]+=1
            self.trend26[r]=[u*.958 for u in self.trend26[r]]
            if change:
                self.taken[r][b]+=1;self.lastgoal[r]=c
                if c in k.pots or c in k.goals:self.trend26[r][b]+=1;self.clock[r]=0
                elif c in k.counters:self.trend26[r][0]+=1
                self.leg[r]=0
            if h==9 and u==1 and c in k.goals:
                self.laps[r]=t-self.due[r];self.due[r]=t
    def features(self,z,t):
        x,h=super().features(z,t)
        k=self.k;i=self.i;j=1-i;s=z[i];q=z[j];hand=z[i+2];mate=z[j+2]
        hot=min(z[4]);cold=max(z[4]);need=sum(max(0,v-20)for v in z[4])
        p=paths(k,s);r=paths(k,q);loc=[s,q];dest=[-1,-1];project=[];f=[]
        for w in (0,1):
            y=loc[w];b=z[(i^w)+2];other=z[(j^w)+2];rt=paths(k,y)
            def near(group):
                return min((u for u in group if u in rt),key=lambda c:rt[c].d,default=-1)
            sites=(near(k.onions),near(k.plates),near(k.goals),k.pots[0],k.pots[1] if len(k.pots)>1 else -1)
            top=-1.e7;prob=[0.]*5
            for n,c in enumerate(sites):
                if c not in rt:continue
                l=z[4][n-3]if n>=3 else 23
                if not (n<=1 if b==1 else n==2 if b==9 else n>=3 and l>20 if b==3 else n>=3 and l<=20):continue
                if n==1:prior=-3. if hot>20 else -2. if other==5 else 2.5 if hot<=7 else .6
                elif n==0:prior=-2.8 if not need else -1.5 if need==1 and other==3 else .65
                elif n>=3:prior=-.58*(l-21) if b==3 else -.14*l
                else:prior=0.
                score=prior+.88*self.drift[w][n]-.34*rt[c].d+.45*(rt[c].first==y%4)
                prob[n]=exp(score)
                if score>top:top=score;dest[w]=c
            total=max(1.e-7,sum(prob))
            for n,v in enumerate(prob):f.extend((v/total,self.drift[w][n]*.3))
            f.extend((self.turns[w]*.07,self.bump[w]*.08,self.idle[w],self.speed[w],self.express[w],
                      min(45,self.clock[w])*.024,self.clock[w]>=26,self.clock[w]>=54,min(30,self.leg[w])*.04,
                      min(80,t-self.due[w])*.013,min(self.laps[w],85)*.013))
            for n in range(4):f.extend((self.trend26[w][n]*.5,self.taken[w][n]*11./(t+30.)))
            proj=[y//4]
            for _ in range(6):
                if dest[w]>=0:y=k.moves[y][paths(k,y)[dest[w]].first]
                proj.append(y//4)
            project.append(proj)
        for a,c in enumerate(self.target[:12]):
            if c not in p or h[a]<-40:f.extend((0.,)*10);continue
            u=s;cross=clash=edge=0
            for l in range(1,min(6,p[c].d)+1):
                v=k.moves[u][paths(k,u)[c].first]
                hit=v//4==project[1][l] or v//4==project[1][l-1] and u//4==project[1][l]
                clash+=hit;cross+=v//4==q//4;edge+=(hit or v//4==q//4)and degree(k,v//4)<=2
                u=v
            f.extend((clash>0,min(3,clash)*.333,cross>0,edge>0,c==dest[1],c==dest[0],p[c].d+2<r.get(c,FAR).d,c==self.lastgoal[1],c==self.lastgoal[0],float(h[a])*.2))
        for l in range(2):
            if l>=len(k.pots):f.extend((0.,)*20);continue
            c=k.pots[l];v=z[4][l]
            for w in (0,1):
                y=loc[w];b=z[(i^w)+2];a0=paths(k,y)
                def via(group):
                    u=min((a0[x]for x in group if x in a0),key=lambda w:w.d,default=None)
                    return u.d+paths(k,u.end).get(c,FAR).d if u else 99
                one=a0.get(c,FAR)
                getplate=one.d if b==5 else via(k.plates)+(0 if b==1 else 3)
                getfood=one.d if b==3 else via(k.onions)+(0 if b==1 else 3)
                finish=closest(k,one.end)[2] if one.d<90 else 90
                due=max(v+1,getplate)+finish
                f.extend((min(22,getplate)*.05,min(22,getfood)*.05,min(20,finish)*.06,v<=20 and getplate<=v+1,
                          v<=20 and v+5>=getplate,v<=20 and due+t<=400,v<=20 and due+t>=396,
                          v==21 and getfood+20+finish+t<=400,v>20 and getfood+20+finish+t>400,
                          max(-10,min(10,getplate-v-1))*.1 if v<=20 else 0.))
        f.extend((t>=366,t>=376,t>=385,need<=1,need==1 and hand==mate==3,hot<=20 and cold>20 and mate==5,
                  dest[0]==dest[1] and dest[0]>=0,self.still[1]>18,self.clock[1]>self.clock[0]+25,self.clock[0]>self.clock[1]+25))
        f.extend(a==b for a,b in zip(project[0][1:],project[1][1:]))
        return np.concatenate((x,np.asarray(f+[0.]*(240-len(f)),'f'))),h
class Partner(Foresee,Canto):
    pass
class Room(Foresee,Forecast):
    pass
