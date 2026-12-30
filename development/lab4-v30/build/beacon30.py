"""A seven-move conflict forecast for both cooks and both stoves."""
from functools import lru_cache
from joint29 import Planner as Original,frames as origin
from atrium25 import navigate
from option25 import paths
import numpy as np
@lru_cache(128)
def frames(k,method):
    order,sign,pick=origin(k,method)
    out=np.empty((len(order),1344),'i');out[:,:1152]=order
    out[:,1152:]=np.arange(1152,1344)
    for j,u in enumerate(pick):
        if u[3]==4:
            out[j,1152:1248]+=96
            out[j,1248:]-=96
    adj=np.ones_like(out,'f');adj[:,:1152]=sign
    return out,adj,pick
def values(k,x,h,p,method):
    order,sign,pick=frames(k,method)
    A,a,B,b,C,c=p
    xx=x[order]*sign
    v=np.tanh(np.tanh(xx@A+a)@B+b)@C+c
    return h+np.take_along_axis(v[:,:18],pick,axis=1).mean(0)
@lru_cache(5200)
def trace(k,s,site):
    r=[s//4]
    for t in range(7):
        pt=paths(k,s)[site]
        if pt.d<=1:return tuple(r+[s//4]*(7-t))
        s=k.moves[s][pt.first]
        r.append(s//4)
    return tuple(r)
@lru_cache(32000)
def conflict(a,b):
    elapsed=closest=8
    for t in range(1,8):
        if a[t]==b[t] or a[t]==b[t-1] and a[t-1]==b[t]:elapsed=min(elapsed,t)
        if a[t]==b[t-1] or b[t]==a[t-1]:closest=min(closest,t)
    return (8-elapsed)*.15,(8-closest)*.14,b[0] in a[1:],a[0] in b[1:]
@lru_cache(6400)
def pattern(k,s,q):
    sites=(k.onions[0],k.plates[0],*k.pots,k.goals[0])
    A=[trace(k,s,c)for c in sites]
    B=[trace(k,q,c)for c in sites]
    ret=np.zeros(192,'f')
    for u in (0,1):
        idx=u*96;z=u+2
        for a in (0,1,z,4):
            for b in (0,1,z,5-z,4):
                ret[idx:idx+4]=conflict(A[a],B[b]);idx+=4
    return ret
@lru_cache(4800)
def dist(k,s,p):
    f=k.onions[0];b=k.plates[0];r=paths(k,s)
    return r[p].d,r[b].d+paths(k,r[b].end)[p].d,r[f].d+paths(k,r[f].end)[p].d
class Beacon(Original):
    def features(self,z,t):
        x,h=super().features(z,t)
        k=self.k;i=self.i
        s=z[i];q=z[1-i];hand=z[i+2];mate=z[3-i]
        f=pattern(k,s,q).copy()
        for u,(p,left) in enumerate(zip(k.pots,z[4])):
            rest=z[4][1-u]
            d,a,c=dist(k,s,p);r,b,g=dist(k,q,p)
            take=max(left+1 if left<=20 else 0,r if mate==5 else b)
            put=r if mate==3 else g
            wait=take-d if left<=20 else put+20-d
            prefill=hand==3 and left<=20 and mate!=3 and wait<=9
            preplate=hand==5 and left==21 and mate==3 and put<=d+4
            v=u*96+80
            f[v:v+10]=[max(-12,min(12,n))*.118 for n in (a-r,c-r,b-d,g-d,a-put-20,c-take,take-d,put-d,wait,wait-4)]
            f[v+10:v+16]=(prefill,preplate,prefill and rest<=20,preplate and rest>20,
                           mate==5 and left<=20 and r<=left+2,mate==3 and left==21 and r<=3)
            if prefill or preplate:
                h[3+u]=.64-.145*d-.116*max(0,wait)-1.38*(mate!=5 and prefill)-1.2*(rest<=20 and preplate)
        return np.concatenate((x,f)),h
    def move(self,z,t):
        if self.pick in (3,4):
            i=self.i;timer=z[4][self.pick-3];hand=z[i+2]
            if (hand==3 and timer<=20)or(hand==5 and timer>20):
                a=navigate(self.k,z[i],z[1-i],self.k.pots[self.pick-3],self.blocked,self.jam,self.still[1])
                return 4 if a==5 else a
        return super().move(z,t)

