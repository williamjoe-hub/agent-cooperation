"""Expected shared-return continuations for a split kitchen with two shared stoves."""
from pathlib import Path
from functools import lru_cache
from math import log
import numpy as np
from dynamics import encode
from track25 import Track
from rescue27 import send

ROOT=Path(__file__).parent
HANDS={1:0,3:1,5:2,9:3}
def local(name,side):
    return ROOT/('duo30_%s_%d.npz'%(name,side))
@lru_cache(6)
def get(name,side):
    with np.load(local(name,side),allow_pickle=False)as d:
        return tuple(d[k]for k in ('states','dims','ticks','actions'))+(d['common']if 'common'in d.files else None,)
def index(z,i,side,model):
    slots,dims=model[:2]
    a=int(slots[side,HANDS[z[i+2]],z[i]])
    b=int(slots[1-side,HANDS[z[3-i]],z[1-i]])
    if a<0 or b<0:return
    p,q=z[4]
    if p==20 or q==20:return
    return (((p-(p>=21))*23+(q-(q>=21)))*int(dims[side])+a)*int(dims[1-side])+b
class Switch:
    def __init__(self,side,names):
        self.side=side
        self.table=[get(x,side)for x in names]
        self.w=Track();self.prev=None;self.value=[0.]*len(names)
        self.start=0;self.run=0;self.until=-1;self.last=None
    def act(self,e,o,z,a,delay,limit,style,remain):
        w=self.w;i=e.role;j=1-i;t=o['step']
        w.observe(e.k,z,i,t)
        before=w.before
        q=index(z,i,self.side,self.table[0])
        if len(self.table)>1 and self.prev is not None:
            action=5 if z[j+2]!=before[j+2]else z[j]%4 if z[j]!=before[j]else None
            for l,tab in enumerate(self.table):
                p=tab[4][self.prev]
                if action is None:
                    prob=int(p[4])+int(p[5])
                    if e.k.moves[before[j]][before[j]%4]==before[j]:prob+=int(p[before[j]%4])
                else:prob=int(p[action])
                self.value[l]=.984*self.value[l]+log((prob+3.)/273.)
        self.prev=q
        w.last=a
        if w.dry>limit or w.pause>4:
            self.until=max(self.until,t+14)
        if q is None or t<self.until or e.active or t<delay or w.strong(delay) or o['remaining']<=remain:return a
        if style==1 and not w.other(delay):return a
        if style==2 and self.side==1:return a
        if style==3 and self.side==0:return a
        who=self.value.index(max(self.value))
        _,_,ticks,pol,_=self.table[who]
        h=o['remaining']
        k=len(ticks)-1
        while k and h*2<int(ticks[k])+int(ticks[k-1]):k-=1
        u=int(pol[i,k,q])
        if u==a:return a
        if hasattr(e,'turns27'):e.turns27.last=u
        if hasattr(e,'track25'):e.track25.last=u
        w.last=u
        return send(e,u)
def play(e,o,old,names,delay=8,limit=24,style=0,remain=4):
    a=old(e,o)
    if e.surface24!=3:return a
    z=encode(e.k,o)
    if not hasattr(e,'twin30'):
        side=int(z[e.role]//4%e.k.w>e.k.w//2)
        e.twin30=Switch(side,names)
    return e.twin30.act(e,o,z,a,delay,limit,style,remain)

