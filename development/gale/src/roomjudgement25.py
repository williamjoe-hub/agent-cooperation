"""When behavior suggests persistent self-service or cooperation, choose a task split."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import flight24
from roomsignals25 import Signals

@lru_cache(1)
def model():
    with np.load(Path(__file__).with_name("roommotion25.npz"),allow_pickle=False)as f:
        return tuple(f[k]for k in 'msAaBb')

def input_row(e,gate):
    s=e.sense24;r=e.track24;w=e.record24
    if r.t>=16 and not gate and hasattr(e,"room_r24"):flight24.profile(e,s,r)
    ps=getattr(r,'skill',(0,)*6);ll=w.stat.features()
    def quant(x):return int(round(x*1000))
    return [r.t,min(s.loss),r.drought,r.delay,r.same,s.frozen,s.clash,s.quiet,
            w.fed,w.cups,w.held,w.sold,w.takes,w.since,w.static,
            quant(s.prob[6]),quant(sum(s.prob[:3])),quant(max(r.fit.cum[3:])/max(1,r.fit.n)),
            quant(ll[0]),quant(ll[5]),quant(ps[4]),quant(ps[5])]
def expected(t):
    if t<14:return False
    if t<=30:return t%2==0
    if t<=68:return t%4==0
    if t<=128:return t%8==0
    if t<=248:return t%16==8
    return t<=352 and t%24==16
def classify(sig,row):
    m,s,A,a,B,b=model()
    x=np.asarray(sig.features(row),dtype='f')
    v=np.clip((x-m)*s,-4.,4.)
    h=np.tanh((v[:,None,:]@A)[:,0]+a)
    z=(h[:,None,:]@B)[:,0]+b
    y=np.exp(z-z.max(1,keepdims=True));y/=y.sum(1,keepdims=True)
    return y.mean(0).tolist()
class Track:
    def __init__(self,level):
        self.level=level
        self.votes=0;self.total=0;self.p=0.;self.first=0
    def choice(self,row,skills):
        t,err=row[0],row[1]
        if not expected(t):return
        bc,warm,share,idle=skills
        self.total+=1
        self.p+=share
        doubt=bc+idle
        level=self.level
        threshold=(.06,.03,.015,.08,.12,.04,.18,.09,.05,.13)[level]
        needed=(2,1,1,3,2,2,3,2,2,2)[level]
        if doubt<threshold and err>.11*t and row[16]<500:
            self.votes+=1
        else:self.votes=0
        if self.votes<needed:return
        if level==7 and t<21:return
        if level==8 and t<18:return
        if level==9 and (t<21 or t<45 and share<.53):return
        if row[19]>130 and not row[8] and not row[9] and not row[10]:return
        return share

