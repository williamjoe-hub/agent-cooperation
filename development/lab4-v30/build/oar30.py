"""Infer collaborators' current tendencies with locally trained reference policies.
There is no access to a teammate's weights. The statistics below reset with each episode.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
from onward29 import Room as Cabin,Hall as Court
ROOT=Path(__file__).parent
@lru_cache(8)
def prototypes(m):
    with np.load(ROOT/('oar30_%d.npz'%m),allow_pickle=False)as f:
        return tuple(f[n]for n in 'AaBbCc')
class Observer:
    def __init__(self,k,z,i,m):
        super().__init__(k,z,i,m)
        self.slow=np.zeros(10,'f')
        self.fast=self.slow.copy()
        self.error=self.slow.copy()
        self.length30=0
        self.window=0.
        self.bank30=prototypes(m)
    def infer30(self,z,t):
        A,a,B,b,C,c=self.bank30
        x=a.copy()
        count=0
        for r in (0,1):
            j=1^r^self.i
            s=z[j];cell=26*(s//4);h=z[2+j]
            x+=A[cell+r];x+=A[cell+2+4*r+s%4]
            count+=2
            if h==3:x+=A[cell+23];count+=1
            elif h==5:x+=A[cell+22];count+=1
            elif h==9:x+=3*A[cell+18];x+=A[cell+21];count+=2
        for g,p in zip(self.k.pots,z[4]):
            u=26*g
            if p>=20:
                if p!=23:x+=(23-p)*A[u+16];count+=1
            else:
                x+=3*A[u+18]
                if p:x+=p*A[u+20]
                else:x+=A[u+21]
                count+=2
        for f,h in z[5]:
            if count>=32:break
            u=26*f
            x-=A[u+11];count+=1
            if count>=32:break
            if h==9:
                x+=3*A[u+18];count+=1
                if count<32:x+=A[u+21];count+=1
            else:x+=A[u+(22 if h==5 else 23)];count+=1
        if t>360 and count<32:x+=A[25]
        v=np.tanh(np.matmul(np.tanh(x)[:,None,:],B)[:,0]+b)
        y=np.matmul(v[:,None,:],C)[:,0]+c
        y-=y.max(1,keepdims=True)
        np.exp(y*.93,out=y)
        y/=y.sum(1,keepdims=True)
        return y
    def note(self,z,a,t):
        x=self.prev
        super().note(z,a,t)
        i=self.i;j=1-i
        change=x[2+j]!=z[2+j]
        if t%5!=1 and not change:return
        p=self.infer30(x,t-1)
        u=x[j];v=z[j]
        if change:q=p[:,5]
        elif u!=v:q=p[:,v%4]
        else:
            q=p[:,4]+p[:,5]
            f=self.k.moves[u][u%4]
            if f==u or f//4==x[i]//4:q+=p[:,u%4]
        self.length30+=1
        self.window=.906*self.window+1
        w=np.log(.012+.955*q)
        self.slow+=w
        self.fast*=.906
        self.fast+=w
        self.error+=q<.08
    def features(self,z,t):
        x,h=super().features(z,t)
        p=self.infer30(z,t)
        diff=self.slow-self.slow.max()
        n=self.length30
        w=np.exp(min(.72,5.2/(n+2)+.094)*diff)
        w/=w.sum()
        tail=np.empty(128,'f')
        v=tail[:110].reshape(10,11)
        v[:,0]=2.1*w-.21
        v[:,1]=np.maximum(-2.,3*diff/(n+5))
        v[:,2]=(self.slow+1.4*n)/(n+4)
        v[:,3]=(self.fast+1.4*self.window)/(self.window+2)
        v[:,4]=self.error*2./(n+3)
        v[:,5:]=.85*(p-.16666667)
        y=w@p
        tail[110::3]=(y-.16666667)*2.2
        tail[111::3]=(y-p.sum(0)*.1)*2
        tail[112::3]=(w@(p*p)-y*y)*4
        return np.concatenate((x,tail)),h
class House(Observer,Cabin):pass
class Hall(Observer,Court):pass

