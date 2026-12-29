"""Use the teammate's completed trips and counter exchanges to adjust task selection."""
import numpy as np
from atrium25 import degree, shelves
from option25 import paths, FAR
from look26 import Partner, Room

class Turns:
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        cells=shelves(k)
        if isinstance(self,Room):cells=tuple(c for c in sorted(k.counters) if c%k.w==3 and degree(k,c)>=2)[:4]
        self.tables=cells
        self.legs=[[[0]*5 for _ in range(4)]for b in range(2)]
        self.history=[[[0]*5 for _ in range(4)]for b in range(2)]
        self.destinations=[[[0]*3 for n in range(2)]for b in range(2)]
        self.stove=[-1,-1];self.lags=[0]*4
        self.pickup=[-1,-1];self.placed=[-1,-1]
    def note(self,z,a,t):
        x=self.prev;k=self.k
        for b in (0,1):
            j=self.i^b
            s=x[j];h=x[j+2];u=z[j+2]
            if h==u:continue
            c=s//4+(-k.w,k.w,1,-1)[s%4]
            row=self.legs[b][(1,3,5,9).index(h)]
            trip=self.leg[b]+1
            row[0]+=1
            row[1]+=int(c in k.onions or c in k.plates) if h==1 else int(c in k.pots or c in k.goals)
            row[2]+=trip;row[3]=max(row[3],trip);row[4]=t
            if c in k.pots:
                self.stove[b]=n=k.pots.index(c)
                record=self.destinations[b][n];record[h==5]+=1;record[2]=t
            if h==1:self.pickup[b]=c
            if c in self.tables:
                n=self.tables.index(c);r=self.history[b][n];r[4]=t
                if h==1:r[0]+=1;r[2]+=self.placed[1-b]==n
                else:r[1]+=1;self.placed[b]=n;r[3]+=self.pickup[b]==c
        if x[5]==z[5]:
            for n in range(len(self.tables)):self.lags[n]+=1
        else:
            before,now=dict(x[5]),dict(z[5])
            for n,c in enumerate(self.tables):self.lags[n]=self.lags[n]+1 if before.get(c)==now.get(c) else 0
        super().note(z,a,t)
    def features(self,z,t):
        core,h=super().features(z,t)
        i=self.i;k=self.k;s=z[i];q=z[1-i];hand=z[2+i];mate=z[3-i]
        f=[]
        for b in (0,1):
            held=(1,3,5,9).index(z[2+(i^b)])
            for j,(n,good,total,longest,last) in enumerate(self.legs[b]):
                avg=total/(n+1)
                f.extend((n>0,good/(n+1),.05*min(30.,avg),.025*min(50,longest),min(90,t-last)/90 if n else 1.,j==held and self.leg[b]>=avg+5))
            for j,(load,plate,last) in enumerate(self.destinations[b]):
                f.extend((min(6,load)*.16667,min(3,plate)*.33333,self.stove[b]==j,last>0 and t-last<24,load>0,plate>0))
        store=dict(z[5])
        for j in range(4):
            c=self.tables[j]if j<len(self.tables)else -1
            for b in (0,1):
                n,w,use,repeat,last=self.history[b][j]
                f.extend((min(5,n)*.2,min(5,w)*.2,use>0,repeat>0,last>0 and t-last<23,c>=0 and self.pickup[b]==c))
            f.extend((c>=0 and self.lags[j]>=11,c>=0 and self.lags[j]>=22 and c in store))
        for n in (0,1):
            if n>=len(k.pots):f.extend((0.,)*12);continue
            c=k.pots[n];v=z[4][n];cost=[]
            for b in (0,1):
                rt=paths(k,z[i^b]);g=z[2+(i^b)]
                def via(item,group):
                    if g==item:return rt.get(c,FAR).d
                    nearest=min((rt[j]for j in group if j in rt),key=lambda r:r.d,default=None)
                    d=100 if nearest is None else nearest.d+paths(k,nearest.end).get(c,FAR).d
                    for pos,value in z[5]:
                        if value==item and pos in rt:d=min(d,rt[pos].d+paths(k,rt[pos].end).get(c,FAR).d)
                    return d+(0 if g==1 else 5)
                a=via(3,k.onions);bowl=via(5,k.plates)
                cost.append((bowl,a))
                f.extend((max(-1.,min(1.,(v+1-bowl)*.1)),bowl<=v+1 and v<=20,g==5 and v<=20 and self.leg[b]>20,g==3 and v==21 and self.leg[b]>16))
            (u,w),(y,r)=cost
            f.extend((.087*max(-12,min(12,u-y)),.087*max(-12,min(12,w-r)),u<y and v<=20,w<r and v==21))
        for p in k.moves[s][:4]:
            c=p//4
            f.extend((c==k.moves[q][q%4]//4 and c!=s//4,c==self.past[0],c==self.past[1],degree(k,c)<=2 and c!=s//4))
        f.extend(t>=cut and not any(y[j]for y in self.destinations[1])for j,cut in enumerate((60,90)))
        f.extend((q//4==k.moves[s][s%4]//4 and s//4==k.moves[q][q%4]//4,mate==hand and mate!=1,0.,0.,0.,0.))
        return np.concatenate((core,np.asarray(f,'f'))),h

class Flow(Turns,Partner):
    pass

class Studio(Turns,Room):
    pass

