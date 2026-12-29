"""Estimate successful handoff locations and who can complete the next service."""
import numpy as np
from terrace25 import Long
from sprout25 import Pass
from option25 import paths

class TransitStats:
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        self.crossings=tuple(sorted(k.bridge))
        self.work=[[[0,0] for c in self.crossings]for _ in range(3)]
        n=len(self.crossings)
        self.holder=[0]*n;self.changed=[0]*n;self.departed=[0]*n
        self.motion=[[0.]*n for _ in range(2)]
        self.speed=[0.,0.];self.drying=0;self.lastcook=[0,0];self.served=[[0,0],[0,0]]
        self.sincehand=[0,0];self.walks=[0,0];self.order=[0,0];self.first=[0,0]
        self.still_me=0;self.dry25=0
    def note(self,z,a,t):
        x=self.previous
        super().note(z,a,t)
        i=self.i;k=self.k
        self.drying+=1
        self.still_me=self.still_me+1 if x[i]==z[i]and x[2+i]==z[2+i]else 0
        for u in (0,1):
            j=i^u;s=x[j];q=z[j];v=x[2+j];h=z[2+j]
            c=s//4+(-k.w,k.w,1,-1)[s%4]
            r=paths(k,s);d=paths(k,q)
            self.sincehand[u]+=1;walk=s//4!=q//4
            self.walks[u]+=walk;self.speed[u]=self.speed[u]*.92+.08*walk
            for n,gate in enumerate(self.crossings):
                self.motion[u][n]=0. if h!=v else .72*self.motion[u][n]+max(-1,min(1,r[gate].d-d[gate].d))
                if h!=v and gate==c:
                    if h==1:
                        self.holder[n]=1+u;self.changed[n]=t
                        self.work[0][n][v==5]+=1
                    else:
                        self.departed[n]=t
                        if self.holder[n]:self.work[1+(self.holder[n]==u+1)][n][h==5]+=1
                        self.holder[n]=0
            if h!=v:
                if v==9 and c in k.goals:self.order[u]+=1
                if c in k.pots:
                    j=k.pots.index(c);self.drying=0
                    self.served[j][h==9]+=1;self.lastcook[j]=t
                if v==1 and h==3 and c in k.onions:self.first[u]=t
                self.sincehand[u]=0
        self.dry25=self.drying
    def features(self,z,t):
        core,h=super().features(z,t)
        k=self.k;feed=self.i if self.side else 1-self.i;cook=1-feed;left=400-t
        b=paths(k,z[feed]);r=paths(k,z[cook]);f=[];stock=dict(z[5])
        first=last=230;count=bowls=0
        def deliver(s):return min(paths(k,s)[a].d for a in k.goals)
        for n,p in enumerate(self.crossings):
            item=stock.get(p,0);u=b[p].d;v=r[p].d;dt=t-self.changed[n]
            count+=item==3;bowls+=item==5
            f.extend((item and dt>=13,item and dt>=23,item and not self.work[1][n][item==5]and dt>18,self.departed[n] and t-self.departed[n]<20))
            for w in (0,1):
                yes=self.work[1][n][w];no=self.work[2][n][w]
                f.extend((yes>0,no>0,min(4,yes)*.25,(yes-no)/(1+yes+no),min(6,self.work[0][n][w])*.15,
                          self.motion[w][n]*.25,self.motion[w][n]>1.25))
            f.extend((max(-9,min(9,u-v))*.105,u<=v,u+2<=v,v+2<=u))
            timing=v if item else max(u+1,v)
            for c,w in zip(k.pots,z[4]):
                edge=paths(k,r[p].end)[c];d=timing+edge.d;to=deliver(edge.end)
                f.extend((edge.d*.11,max(-14,min(14,w+1-d))*.07,w<=20 and d<=w+1,w<=20 and left>=max(d,w+1)+to,w==21 and left>=d+21+to))
                if item==5 and w<=20:first=min(first,max(d,w+1)+to)
                if item==3 and w==21:last=min(last,d+21+to)
        need=0;hot=min(z[4])
        for j,c in enumerate(k.pots):
            w=z[4][j];need+=max(0,w-20);eta=r[c].d;goal=deliver(r[c].end)
            f.extend((self.lastcook[j]>0 and t-self.lastcook[j]<20,self.served[j][0]/(1+self.served[0][0]+self.served[1][0]),
                      self.served[j][1]!=0,self.served[j][0]==0 and t>=45,eta*.08,goal*.11,max(eta,w+1)+goal<=left and w<=20,
                      w==21 and eta+21+goal<=left,z[2+cook]==3 and w==21,z[2+cook]==5 and w<=20))
        for u in (0,1):
            f.extend((self.speed[u],min(1.,self.sincehand[u]*.04),self.sincehand[u]>=9,self.sincehand[u]>=22,
                      self.order[u]>0,self.order[u]*35./(t+30),self.first[u]>0,self.walks[u]/(t+3)))
        f.extend(left<=v for v in (5,10,15,20,25,30,35,40,46,56))
        f.extend((bowls==0,bowls>1,need>count,need<count,need==0,hot<=20 and not bowls,count==0,count>=3,
                  self.drying>23,self.drying>43,first<=left,last<=left,left<first and left<last,
                  z[2+feed]==5 and z[2+cook]==5,z[2+feed]==3 and z[2+cook]==3,0.,0.,0.))
        return np.concatenate((core,np.array(f,'f'))),h

class Carry(TransitStats,Pass):
    pass
class Relay(TransitStats,Long):
    pass
