"""Track how often the teammate pursues a reachable job and actually completes it."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from option25 import paths
from arrival25 import predict,bank
ROOT=Path(__file__).parent
class Pace:
    def __init__(self):
        self.r=[[0]*17 for _ in range(4)]
        self.hit=[0]*4
        self.back=-1
        self.visit={}
        self.gaps=[0]*5
        self.run=0
        self.cross=0
        self.same=0
        self.last=-1
    def observe(self,k,z,i,t,w):
        if not t:return
        j=1-i;x=w.before
        s=x[j];q=z[j];held=x[2+j]
        kind=(1,3,5,9).index(held)
        handChanged=held!=z[2+j]
        moved=s//4!=q//4
        contact=x[i]//4 in (p//4 for p in k.moves[s][:4])
        c=s//4+(-k.w,k.w,1,-1)[s%4]
        stock=dict(x[5])
        a=paths(k,s);b=paths(k,q)
        if held==1:
            targets=list(k.onions if max(x[4])>20 else ())
            if min(x[4])<=20:targets.extend(k.plates)
            targets.extend(d for d,h in x[5]if h==9 or h==3 and max(x[4])>20 or h==5 and min(x[4])<=20)
        elif held==9:targets=k.goals
        elif s in k.feed:targets=[d for d in k.bridge if d not in stock]
        else:targets=[d for d,timer in zip(k.pots,x[4])if (timer>20)==(held==3)]
        valid=[d for d in targets if d in a]
        before=min((a[d].d for d in valid),default=90)
        after=min((b[d].d for d in valid),default=90)
        offer=any(b[d].d<a[d].d for d in valid)
        early=held==5 and c in k.pots and 0<x[4][k.pots.index(c)]<=20
        work=handChanged and c in valid
        switch=handChanged and c in k.counters
        facing=c in valid and not early
        idle=s==q and not handChanged
        waits=idle and not early and not contact
        drew=not moved and s!=q
        back=moved and self.back==q//4
        flags=(True,handChanged,work,switch,facing,facing and not handChanged,after<before,after>before,
               before<90,offer,offer and after>=before,moved,waits,drew and not offer,back,contact,early)
        v=self.r[kind]
        for h,u in enumerate(flags):v[h]+=int(u)
        if handChanged:self.hit[kind]=t
        if moved:self.back=s//4
        self.run=self.run+1 if waits else 0
        self.same=self.same+1 if idle else 0
        self.gaps[0]=max(self.run,self.gaps[0])
        self.gaps[1]=max(self.same,self.gaps[1])
        self.gaps[2]=max(w.nochange,self.gaps[2])
        self.gaps[3]=max(w.blocked,self.gaps[3])
        self.gaps[4]=max(w.still,self.gaps[4])
        self.visit[q//4]=self.visit.get(q//4,0)+1
        if switch and self.last==c:self.cross+=1
        if handChanged:self.last=c
    def vector(self,k,z,i,t,w,base):
        arr=base.vector(k,z,i,t,w) if k.bridge else base.feature(k,z,i,t,w)
        extra=[min(1,t/110.),w.strong(5),w.other(5),len(self.visit)/t,max(self.visit.values(),default=0)/t,self.cross/t]
        for d in self.gaps:extra.extend((d/t,min(d,12)/12))
        for j,r in enumerate(self.r):
            n=2+r[0]
            extra.extend((r[0]/t,self.hit[j]>0,r[5]/(1+r[4]),r[2]/(1+r[1]),r[10]/(1+r[9]),r[12]/(1+r[8]),r[11]/(1+r[0])))
            extra.extend(u/n for u in r[1:])
        extra.extend(min(1,abs(v)/t)for v in w.ll)
        extra.extend((min(w.bad)/t,max(w.ll)/t,w.still/t,w.nochange/t))
        return np.concatenate((arr,np.asarray(extra,'f')))
    def vote(self,k,z,i,t,w,base):
        return predict(self.vector(k,z,i,t,w,base),bank(ROOT/('tempo29_wall.npz' if k.bridge else 'tempo29_floor.npz')))

