"""Estimate movement under local policy ensembles. All state is per round."""
from functools import lru_cache
import numpy as np
from mimic26 import transitions,feature,get,assess
from arrival25 import bank,predict

@lru_cache(3)
def actors(file):
    with np.load(file,allow_pickle=False)as f:return tuple(f[key]for key in 'AaBbCc')

def grid(k,z,i,params):
    A,a,B,b,C,c=params
    s=z[1-i];v=s//4*26;q=z[i];u=q//4*26
    p=a+A[v]+A[u+1]+A[v+2+s%4]+A[u+6+q%4]
    for x,h in ((v,z[3-i]),(u,z[2+i])):
        if h==3:p+=A[x+23]
        if h==5:p+=A[x+22]
        if h==9:p+=3*A[x+18]+A[x+21]
    for pos,h in zip(k.pots,z[4]):
        x=pos*26
        if h>=20:p+=(23-h)*A[x+16]
        else:
            p+=3*A[x+18]+h*A[x+20]
            if not h:p+=A[x+21]
    for pos,h in z[5]:
        x=pos*26
        p-=A[x+11]
        if h==9:p+=3*A[x+18]+A[x+21]
        else:p+=A[x+22+(h==3)]
    y=(np.tanh(np.tanh(p)[:,None,:]@B+b)@C+c)[:,0]
    f=np.exp(y-y.max(1,keepdims=True))
    return f/f.sum(1,keepdims=True)

class Signal:
    def __init__(self):
        self.n=0
        self.im=np.zeros(7,'f')
        self.weight=np.zeros((4,3))
        self.total=np.zeros((3,3))
        self.cum=np.zeros(8)
        self.valid=0
    def watch(self,k,z,i,t,w,template,network):
        if t==0 or t>86:return
        a=w.before
        legal=np.zeros(6,'f')
        for b in transitions(k,a,z,i,w.last):legal[b]=1
        if not legal.sum():return
        x=np.asarray(feature(k,a,1-i,t-1),'f')
        obs=assess(x,legal,get(template))
        likelihood=grid(k,a,i,actors(network))@legal
        self.update(obs,likelihood,legal.sum())
    def update(self,obs,likelihood,tot):
        self.n+=1;self.im+=obs
        q=likelihood*.945+tot*(.055/6.)
        self.cum+=np.log(q)
        v=np.array([obs[1],q[:4].mean(),q[4:].mean()])
        scores=np.log(np.maximum(v,.003))
        self.weight[0]+=scores
        self.weight[1]=.89*self.weight[1]+scores
        self.weight[2]+=v
        self.weight[3]+=v<.075
        if np.ptp(v)>.21 and tot<=3:
            self.valid+=1
            self.total[0]+=scores
            self.total[1]+=v==v.max()
            self.total[2]+=v==v.min()
    def vector(self):
        n=max(1,self.n);d=max(1,self.valid)
        add=list(self.im/n)+[d/n]
        for i,v in enumerate(self.weight):
            x=v/(n if i!=1 else min(9,n))
            add.extend(x);add.extend((x[0]-x[1],x[0]-x[2],x[1]-x[2]))
        for v in self.total:
            x=v/d
            add.extend(x);add.extend((x[0]-x[1],x[0]-x[2],x[1]-x[2]))
        high=np.sort(self.cum.reshape(2,4),axis=1)/n
        for v in (high[:,3],high[:,2],high.mean(1)):
            add.extend((v[0],v[1],v[0]-v[1],v[0]-self.weight[0,0]/n,v[1]-self.weight[0,0]/n))
        return add

TICKS=(11,15,21,29,38,52,67,82)
def vector(summary,m,t,w,p):
    v=summary.vector()
    v.extend([t/82.,t>=29,t>=50,w.silent/t,w.dry/t,min(w.bad)/t,max(w.ll)/t*.25,w.moved/t,w.jams/t,w.strong(7),w.other(6),w.fed*7./t,w.ready*10./t])
    v.extend(p)
    v.extend(1. if m==j else 0. for j in range(10))
    return np.asarray(v,'f')

