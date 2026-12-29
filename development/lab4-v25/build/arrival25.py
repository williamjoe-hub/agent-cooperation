"""Infer observable conventions from the current interaction, never from earlier games."""
from functools import lru_cache
from sense24 import Style
from option25 import closest
import numpy as np
class Arrival:
    def __init__(self):
        self.s=Style()
        self.events=[]
        self.progress=[0,0];self.last=[0,0]
        self.unproductive=self.meals=0
        self.trip=[0]*10;self.visits={}
        self.hold=0;self.wait=0;self.turns=0;self.sold=0;self.fed=0;self.plated=0
        self.trouble=0;self.preceding=None
    def watch(self,k,z,i,t,last):
        s=self.s
        s.last=last
        x=s.previous
        s.update(k,z,i)
        if x is None:return
        self.unproductive+=1
        for role in (0,1):
            j=role^i
            h=x[2+j];g=z[2+j];a=x[j];u=z[j]
            c=a//4+(-k.w,k.w,1,-1)[a%4]
            task=(h!=g and c in k.pots)
            end=(h==9 and c in k.goals and g==1)
            if task or end:
                self.progress[role]+=1;self.last[role]=t;self.unproductive=0
                self.meals+=end
                if role:
                    self.sold+=end;self.fed+=task and h==3;self.plated+=task and h==5
        moved=u//4!=a//4;change=g!=h;turn=a!=u and not moved
        self.turns+=turn;self.wait=0 if moved else self.wait+1
        self.hold=self.hold+1 if not change else 0
        key=a,h,x[2+i],x[4]
        new=(u,g)
        near=abs((a//4)%k.w-(x[i]//4)%k.w)+abs(a//4//k.w-x[i]//4//k.w)<=1
        stock=dict(x[5]);station=c in k.counters
        valid=((h==1 and (c in k.plates or c in k.onions or c in stock)) or
               (h==9 and c in k.goals) or (h!=1 and station and c not in stock) or
               (h in (3,5) and c in k.pots and (x[4][k.pots.index(c)]>20 if h==3 else x[4][k.pots.index(c)]==0)))
        norm=closest(k,a)
        looking=(a//4+(-k.w,k.w,1,-1)[a%4])==x[i]//4
        again=self.visits.get(key)
        self.visits[key]=new
        from_pot=c in k.pots
        events=[moved,change,turn,near,looking,valid,change and valid,not change and valid and a==u,a==u and not change,
                h==1 and not change and not moved,h==3 and not moved,h==5 and not moved,h==9 and not moved,
                h==3 and norm[0]<=1 and not change,h==5 and norm[1]<=1 and not change,
                a==u and not change and not near and not (h==5 and from_pot and min(x[4])<=20),
                a%4==u%4 and moved,a%4^1==u%4 and moved,
                h==1 and c in k.plates and g==5 and min(x[4])>20,h==1 and c in k.onions and g==3 and max(x[4])<=20,
                h==1 and station and change,h!=1 and station and change,
                h==3 and c in k.pots and g==1,h==5 and c in k.pots and g==9,h==9 and c in k.goals and g==1,
                x[i]//4==z[i]//4 and near,near and not moved,near and not moved and a==u and h==g,
                again is not None,again==new,again is not None and again!=new,
                self.hold>13,self.hold>21,self.wait>=3,self.wait>=6,self.wait>=12,
                self.unproductive>=20,self.unproductive>=32,self.unproductive>=50,
                change and t<=12,change and g==3 and t<=8,
                h==x[i+2] and h!=1,x[4][0]<=20,any(v==0 for v in x[4]),len(x[5])>=1,len(x[5])>=2,
                moved and self.preceding==u//4,self.s.clash>=2,turn and not valid and c not in k.floor]
        self.preceding=a//4
        if not self.events:self.events=[0]*len(events)
        for n,yes in enumerate(events):
            if yes:self.events[n]+=1
        if change and station:self.trip[h]+=1
        self.trouble+=self.wait>=5 or self.s.clash>=3
    def features(self,k,z,i,t,m):
        s=self.s
        f=s.features(k)
        if not s.events:return None
        count=max(1,t)
        f.extend(v/count for v in self.events)
        f.extend(min(2.,v*8./(count+5.)) for v in self.progress)
        f.extend(min(2.,v*12./(count+5.))for v in (self.meals,self.sold,self.fed,self.plated))
        f.extend(min(1.,n*.1)for n in (self.hold,self.wait,self.unproductive,s.quiet,s.frozen))
        f.extend(v!=0 for v in self.events)
        f.extend(min(1.,x*.1) for x in sorted(s.loss))
        f.extend(v!=0 for v in self.progress)
        f.extend(v>0 for v in (self.sold,self.fed,self.plated))
        f.extend((len(self.visits)/count,self.trouble/count,self.turns/count,k.w/9.,z[i]//4%k.w<k.w//2))
        f.extend(m==a for a in range(10))
        return f
    def vote(self,k,z,i,t,m,weights):
        f=self.features(k,z,i,t,m)
        if f is None:return np.array([.2]*5)
        return predict(np.asarray(f,dtype='f'),weights)
@lru_cache(2)
def bank(path):
    with np.load(path,allow_pickle=False)as z:return tuple(z[key]for key in ('center','gain','A','a','B','b','C','c'))
def predict(x,weights):
    center,gain,A,a,B,b,C,c=weights
    y=np.clip((x-center)*gain,-4,4)
    logits=np.tanh(np.tanh(y@A+a)@B+b)@C+c
    p=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


