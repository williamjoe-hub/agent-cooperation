"""Map-independent recognition from the moves observed during one episode."""
from functools import lru_cache
import numpy as np
from cross import predict
from dynamics import step
from option25 import closest
class Record:
    def __init__(self):
        self.prev=None;self.last=4;self.prevstep=-1
        self.n=0;self.err=[0,0,0]
        self.pair={};self.visit={};self.nturn=0
        self.hand=0;self.stay=0
        self.votes=None
        self.stats=None
        self.rec=[]
    def watch(self,k,z,i):
        old=self.prev;self.prev=z
        if old is None:return
        j=1-i;last=self.last
        s,q,h,g,ts,stock=old[i],old[j],old[i+2],old[j+2],old[4],old[5]
        q1,g1=z[j],z[2+j]
        self.n+=1
        err=[]
        for a in (0,1,2):
            u=predict(k,old,j,a)
            v,_=step(k,old,*((u,last) if i else (last,u)))
            target=int((v[j],v[j+2])!=(q1,g1))
            self.err[a]+=target;err.append(target)
        v=q1%4 if q!=q1 else 5 if g!=g1 else 4
        # No hidden action is used. A failed interaction is equivalent to standing still.
        move=q1//4!=q//4;turn=q1%4!=q%4;touch=g!=g1
        me=old[i]//4
        front=q//4+(-k.w,k.w,1,-1)[q%4]
        blocked=(front==me or k.moves[s][last]//4==q//4)
        self.stay=0 if move else self.stay+1
        self.hand=0 if touch else self.hand+1
        key=(q,g,ts[0] if ts[0]>=21 else 1 if ts[0]>0 else 0,ts[-1] if ts[-1]>=21 else 1 if ts[-1]>0 else 0)
        prior=self.pair.get(key)
        self.pair[key]=v
        k0=self.visit.get(q//4,0);self.visit[q//4]=k0+1
        self.rec.append(q//4)
        if len(self.rec)>14:del self.rec[0]
        prev=self.prevstep;self.prevstep=v
        contact=front in k.pots
        goal=front in k.goals
        wall=front in k.counters
        p=closest(k,q);l=closest(k,q1)
        preferred=3 if g==3 or g==5 else 2 if g==9 else 0
        progress=min(p[3:])-min(l[3:]) if preferred==3 else p[preferred]-l[preferred]
        need=any(t>20 for t in ts);wait=any(t<=20 for t in ts)
        plate=front in k.plates
        should=(contact and ((g==3 and ts[k.pots.index(front)]>20)or(g==5 and ts[k.pots.index(front)]==0))or
                goal and g==9 or g==1 and (plate and wait or front in k.onions and need))
        stats=[min(err),max(err),int(min(err)!=max(err)),move,turn,touch,turn and not move,move and not turn,
               not move and not turn and not touch, self.stay>=4,self.stay>=9,self.hand>=20,self.hand>=38,
               g==1,g==3,g==5,g==9,not move and g==1,not move and g==3,not move and g==5,
               move and q%4==(q1%4^1),turn and q%4==(q1%4^1),
               prev<4 and prev==v,prev==4 and v==4,blocked,blocked and not move,
               min(err)and not move,min(err)and move,prior is not None,prior==v,
               int(k0>=3),int(k0>=9),len(set(self.rec))*.08,contact,should,should and not touch,not should and touch,
               wall and touch,not goal and g==9 and touch,not contact and g==3 and touch,plate and touch and not wait,
               g==1 and g1==3,g==1 and g1==5,g==3 and contact and touch,g==5 and contact and touch,g==9 and goal and touch,
               need,wait,0 in ts,h==g and h!=1,int(len(stock)>0),progress>0,progress<0,move and not progress]
        for idx in range(4):
            a=min(p[3:]) if idx==3 else p[idx]
            b=min(l[3:]) if idx==3 else l[idx]
            stats.extend((int(a==1),int(a<b and g==1),int(a>b and g==1),int(a>b and g!=1)))
        if self.stats is None:self.stats=[0.]*len(stats)
        for c,x in enumerate(stats):self.stats[c]+=x
    def features(self):
        n=max(1,self.n)
        return [min(self.err)/n,max(self.err)/n,self.n/400,min(1,self.n/48)]+[v/n for v in self.stats]
    def infer(self,path):
        if self.n<8:return (1.,0.,0.,0.)
        if self.votes is not None and self.n>40 and self.n%5:return self.votes
        mean,sd,nets=load(path)
        x=np.clip((np.asarray(self.features(),'f')-mean)*sd,-4,4)
        total=0
        for A,a,B,b,C,c in nets:
            y=np.tanh(np.tanh(x@A+a)@B+b)@C+c
            w=np.exp(y-y.max());total=total+w/w.sum()
        self.votes=tuple(map(float,total/len(nets)))
        return self.votes
@lru_cache(1)
def load(path):
    with np.load(path,allow_pickle=False)as a:
        return a['center'],a['inv'],tuple(tuple(a[str(i)+k] for k in 'AaBbCc')for i in range((len(a.files)-2)//6))

