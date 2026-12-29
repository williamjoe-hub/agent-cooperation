"""Short-horizon intervention values estimated from paired simulated continuations."""
from functools import lru_cache
import numpy as np
from sprout25 import logits
@lru_cache(14)
def read(path):
    with np.load(path,allow_pickle=False)as f:
        return tuple(f[k] for k in 'AaBbCc')
def feature(x,h,y):
    mask=h>-40
    values=(np.maximum(y,-10.)-y.max(axis=-1,keepdims=True))*.13
    return np.concatenate((x,np.where(mask,h*.24,-1.1),np.maximum(-1.45,values),mask),axis=-1).astype('f',copy=False)
def evaluate(x,h,y,m):
    a,b,c,d,e,f=m
    u=feature(x,h,y)
    return np.tanh(np.tanh(u@a+b)@c+d)@e+f
def intervene(v,h,y,current,level,crowded=False):
    # Keep the actor in control unless expected orders outweigh a switch.
    if level==0:return current
    margin=(.032,.065,.105,.155,.055,.091,.136,.168,.12,.166,.20,.234)[(level-1)%12]
    scale=(.002 if level<=4 else .006 if level<=8 else .009)
    score=v+np.maximum(-14.,y-y.max())*scale
    score[h<-40]=-90.
    if level<=8:score[12:]-=.042
    if not crowded and level>4:margin+=.023
    a=int(score.argmax())
    return a if score[a]>score[current]+margin else current
def process(self,z,t,p,path,level,room=True,perturb=0):
    u=self.move(z,t)if self.pick>=0 else -1
    if u>=0:return u
    x,h=self.features(z,t)
    y=logits(x[:len(p[0])],h,p)
    a=int(y.argmax())
    shake=((self.tail>=3 and self.tail%4==3)or(self.empty>=28 and self.empty%5==3)or(self.blocked>=7 and t%5==0))
    if room and shake or not room and perturb and shake:
        alt=y.copy();alt[a]-=100
        b=int(alt.argmax())
        if h[b]>-40:a=b
    if level and t>12 and (not shake or level>8):
        values=evaluate(x,h,y,read(path))
        busy=bool(self.empty>22 or self.jam or self.blocked or self.hold[1]>19)
        new=intervene(values,h,y,a,level,busy)
        if new!=a:self.branches=getattr(self,'branches',0)+1
        a=new
    self.pick=a;self.tick=t
    u=self.move(z,t)
    return u if u>=0 else 4
