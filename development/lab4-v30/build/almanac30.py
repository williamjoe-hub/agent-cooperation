"""Read an individual partner's recent motion and longer-term habits."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from option25 import paths
@lru_cache(2)
def bank():
    with np.load(Path(__file__).parent/'almanac30.npz',allow_pickle=False)as f:
        return tuple(f[n] for n in 'AaBbCcDd')
LOC={1:0,3:1,5:2,9:3}
def frame(agent):
    z=agent;k=z.k;w=k.w;go=k.moves
    def clip(value,d):return min(d,max(-d,value))/d
    def cell(p):return p//4+z.dirs[p%4]
    x=np.zeros(256,'f')
    s,q=z.p;u,v=z.h;a=q//4;b=s//4;t=z.t
    dx=b%w-a%w;dy=b//w-a//w;md=abs(dx)+abs(dy)
    x[LOC[v]]=x[4+LOC[u]]=x[8+q%4]=x[12+s%4]=1
    inv=tuple(z.stock.values())
    x[16:32]=(clip(dx,6),clip(dy,6),md<=2,md==1,a%w*.125,a//w*.125,b%w*.125,b//w*.125,
              z.i,t>365,clip(400-t,44),clip(z.dry,30),clip(inv.count(3),3),clip(inv.count(5),2),9 in inv,clip(t,120))
    here,there=paths(k,q),paths(k,s);needs=0
    for j,v0 in enumerate(z.timer):
        p=z.cells[2+j]
        x[32+12*j:44+12*j]=(v0==23,v0==22,v0==21,v0<=20,v0==0,clip(v0,20),v0<7,v0<13,
             clip(v0-here[p].d+1,8),clip(v0-there[p].d+1,8),clip(z.pots[1][j],6),clip(z.pots[1][2+j],3))
        needs+=max(0,v0-20)
    x[56:64]=(needs==0,needs==1,needs>=4,min(z.timer)<=20,clip(z.still[1],6),clip(z.hold[1],11),clip(z.quiet[1],22),clip(z.still[0],6))
    for j,target in enumerate(z.cells[:5]):
        d=here[target].d;act=here[target].first;after=go[q][act]//4
        x[64+j*16+act]=1
        x[70+j*16:80+j*16]=(clip(d,15),clip(d-there[target].d,7),d==1,d==2,d<=4,
                            act==q%4,after==b,after==go[s][s%4]//4,cell(q)==target,cell(s)==target)
    for j,r in enumerate(go[q][:4]):
        c=r//4;adj=a+z.dirs[j];key=z.kind[adj]
        x[144+j*10:154+j*10]=(c!=a,c==b,c==z.previous[1],c==go[s][s%4]//4,z.deg[c]*.25,key==6,adj in z.stock,
                               key in (3,4),key<=2,clip(abs(c%w-b%w)+abs(c//w-b//w)-md,1))
    for j,v0 in enumerate(z.trail[:4]):x[184+10*j+v0]=1
    for j in range(8):
        x[j+224]=clip(z.count[1][j],5)
        x[j+232]=clip(t-z.since[1][j],28)if z.since[1][j] else 1.25
    for j,v0 in enumerate(z.recent[1][:2]):x[240+j*8+v0]=1
    return np.rint(x*64.)*(1/64)
class Memory:
    def __init__(self):
        self.signal=np.zeros(64,'f')
        self.w=bank()
    def read(self,z):
        A,a,B,b,C,c,D,d=self.w
        early=np.tanh(frame(z)@A+a)
        sample=np.tanh(early@B+b)
        m=self.signal
        m[:32]=.81*m[:32]+.19*sample[:32];m[32:]=.96875*m[32:]+.03125*sample[32:]
        y=np.tanh(np.concatenate((early,m))@C+c)
        logits=y@D+d
        ix=(0,6,19,32,40,48,54,60,64)
        for i,j in zip(ix,ix[1:]):
            p=logits[i:j]
            np.exp(p-p.max(),out=p);p/=p.sum()
        self.context=np.concatenate((m,y,logits,early[:32]))
        return self.context

