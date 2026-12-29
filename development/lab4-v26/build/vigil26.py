"""Primitive actor with directional task proposals, detour costs, and temporary counter use."""
from atrium25 import Canto,degree
from option25 import paths,FAR
from sprout25 import load,logits
import numpy as np

class Vigil(Canto):
    def __init__(self,k,z,i):
        super().__init__(k,z,i)
        self.older=[-1,-1]
        self.recent=[-1,-1]
        self.clogs=0
        self.alt=[0,0]
    def note(self,z,a,t):
        x=self.prev
        super().note(z,a,t)
        i=self.i;k=self.k
        for b in (0,1):
            j=i^b
            back=z[j]//4==self.older[b] and x[j]//4!=z[j]//4
            self.alt[b]=min(16,self.alt[b]+2)if back else max(0,self.alt[b]-1)
            self.older[b]=x[j]//4
            if z[2+j]!=x[2+j]:self.recent[b]=x[j]//4+(-k.w,k.w,1,-1)[x[j]%4]
        self.clogs=self.clogs+1 if x[0]//4==z[0]//4 and x[1]//4==z[1]//4 else 0
    def features(self,z,t):
        src,bias=super().features(z,t)
        k=self.k;i=self.i
        s=z[i];q=z[i^1];hand=z[2+i];mate=z[3-i]
        near=s//4;other=q//4;ahead=k.moves[q][q%4]//4
        p=paths(k,s);r=paths(k,s,other)
        ts=z[4];l=min(ts);need=sum(max(x-20,0)for x in ts)
        votes=[[-5.]*7 for _ in range(6)]
        for a in range(12):
            c=self.target[a]
            if c<0 or bias[a]<-40.:continue
            u=p[c].first;dist=p[c].d
            detour=r.get(c,FAR);v=detour.first;det=detour.d
            w=float(bias[a]);group=0 if a<2 else 1 if a<3 else 2 if a<5 else 3 if a<6 else 4 if hand==1 else 5
            hit=k.moves[s][u]//4==other
            if a in (3,4) and u==5 and hand==5 and ts[a-3]:u=4
            votes[u][group]=max(votes[u][group],w-1.15*hit)
            if det<90 and v!=u and hit and det<=dist+6 and v!=5:votes[v][group]=max(votes[v][group],w-.38*(det-dist)+.22)
            if u<4 and not hit and v!=u and det==dist:votes[v][group]=max(votes[v][group],w-.15)
            if u<4 and k.moves[s][u]//4==ahead and v!=u and det-dist<=4:votes[v][group]=max(votes[v][group],w-.3*(det-dist))
        shift=(-k.w,k.w,1,-1)
        c0=near+shift[s%4];hot=c0 in k.pots and hand==5 and 0<ts[k.pots.index(c0)]<=20
        jam=bool(self.blocked or self.jam or self.tail>=4 or self.empty>24)
        stock=dict(z[5]);h=[];f=[]
        for a,nextpose in enumerate(k.moves[s]):
            pos=nextpose//4;c=pos+shift[nextpose%4];g=stock.get(c,0)
            turn=near==pos and a<4;hop=pos==other;bump=pos==ahead and near!=pos
            if c in k.onions or c in k.plates:use=hand==1
            elif c in k.pots:
                timer=ts[k.pots.index(c)]
                use=hand==3 and timer>20 or hand==5 and timer<=20
            elif c in k.goals:use=hand==9
            elif c in k.counters:use=bool(g)==(hand==1)
            else:use=False
            cross=c in k.counters and degree(k,c)>=2
            if (a==5 or turn)and use and c in k.counters:
                if hand==1:rv=4.8 if g==9 else 2.2 if (need>0 if g==3 else l<=20)else -2.9
                elif hand==9:rv=-3.7
                elif (need==0 if hand==3 else l>20):rv=2.2
                else:rv=-1.8 if cross else -3.1
                votes[a][6]=max(votes[a][6],rv-.55*turn)
            raw=max(votes[a]);h0=raw*.96 if raw>-4.95 else -2.85 if jam else -4.15
            if a==4:h0=max(h0,3.5 if hot else -2.55 if jam else -3.15)
            if a<4:
                if turn and (not use or nextpose==s):h0=-80.
                if hop:h0-=.58+.65*bool(self.blocked)
                if bump:h0-=.36
                if pos==self.older[0] and self.alt[0]>=3 and pos!=near:h0-=.75
                if turn and use and c in k.pots and hand==5 and ts[k.pots.index(c)]>10:h0-=.56
            elif a==5 and (not use or hot):h0=-80.
            h.append(h0)
            f.extend(v*.2 for v in votes[a])
            f.extend((use,hop,bump,cross,pos==self.older[0],pos==self.older[1],a==5 or turn,c==self.recent[0],c==self.recent[1],h0*.18 if h0>-40 else -1.5))
        f.extend((min(10,self.clogs)*.1,self.alt[0]*.08,self.alt[1]*.08,mate==3 and need==1,mate==5 and l<=20,hot,jam,min(len(stock),5)*.2,min(60,self.empty)/60.,near==ahead))
        return np.concatenate((src,np.asarray(f,'f'))),np.asarray(h,'f')
    def take(self,z,t,p):
        y=logits(*self.features(z,t),p)
        self.pick=int(y.argmax())
        return self.pick
