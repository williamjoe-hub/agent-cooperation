"""Estimate the transfer window at every accessible counter from this episode alone."""
import numpy as np
from bay26 import Bay
from option25 import paths

class Quay(Bay):
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        self.v=[[0]*7 for _ in range(7)]
        self.lastFrom=[-1]*2
        self.waited=[0]*2
        self.used=[0]*2
        self.met=[0]*2
        self.picked=[0]*2

    def note(self,z,a,t):
        x=self.previous
        k=self.k
        i=self.i
        j=1-i
        carry=self.hold[1]+1
        super().note(z,a,t)
        u=x[j]
        v=z[j]
        offsets=(-k.w,k.w,1,-1)
        c=u//4+offsets[u%4]
        p=x[i]//4+offsets[x[i]%4]
        h=x[2+j]
        g=z[2+j]
        if h!=g and g in (3,5):
            self.picked[g==5]=t
        prev,cur=paths(k,u),paths(k,v)
        near,seen,own,took,away,posted,eta=self.v
        old,new=dict(x[5]),dict(z[5])
        for r,cell in enumerate(self.cells):
            d=cur[cell].d
            e=prev[cell].d
            near[r]+=d<=3
            seen[r]+=d<=1
            eta[r]=max(-12,min(12,eta[r]-(eta[r]>0)+(eta[r]<0)+3*((e>d)-(e<d))))
            if p==cell and x[i+2]!=1 and z[i+2]==1:
                own[r]=t
            if cell in new and cell not in old:
                posted[r]=t
            away[r]=away[r]+1 if cell in new and d>4 else 0
            if cell==c and h!=g:
                slot=int(h==5 or g==5)
                self.lastFrom[slot]=r
                if not self.side or h==1:
                    self.used[slot]+=1
                    self.waited[slot]+=min(36,t-own[r]if self.side else carry)
                    took[r]+=h==1
                self.met[slot]+=1

    def features(self,z,t):
        x,h=super().features(z,t)
        i=self.i
        j=1-i
        g=z[2+j]
        u=z[2+i]
        mine,theirs=paths(self.k,z[i]),paths(self.k,z[j])
        near,seen,own,took,away,posted,eta=self.v
        stock=dict(z[5])
        f=[]
        for c in self.targets[:7]:
            if c<0:
                f.extend([0.]*16)
                continue
            r=c//self.k.w-1
            d,e=mine[c].d,theirs[c].d
            v=stock.get(c,0)
            obj=v or (u if self.side else g)
            a=int(obj==5)
            f.extend((min(1.5,near[r]*5./(t+16)),min(1.5,seen[r]*13./(t+16)),eta[r]/9.,eta[r]>1 and e<=3,
                      self.lastFrom[a]==r,self.lastFrom[1-a]==r,(took[r]+.5)/(1+sum(self.received[r])+sum(self.given[r])),
                      away[r]>9,away[r]>22,v and t-posted[r]>25,abs(d-e)*.15,(d-e)*.15,d+1<=e,e<=1,
                      (e-d if self.side else d-e)>1 and obj==5,(e-d if self.side else d-e)>1 and obj==3))
        for b in (0,1):
            f.extend((g==(5 if b else 3),min(1.6,self.met[b]*16./(t+20)),self.lastFrom[b]>=0,
                      min(1.5,(t-self.picked[b])*.025),self.waited[b]/(24.*(self.used[b]+1)),
                      min(1.6,self.used[b]*24./(t+28)),min(1.5,(t+3.)/(36.*(self.used[b]+1))),min(2.,t*.008)*(self.used[b]==0)))
        return np.concatenate((x,np.asarray(f,'f'))),h

