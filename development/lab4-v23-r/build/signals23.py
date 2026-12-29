"""A sequential observation model. Unobservable moves with identical outcomes are marginalized."""
from belief20 import Belief
from detect20 import locate
from dynamics import step
import numpy as np
import math
class Trace(Belief):
    def __init__(self):
        super().__init__()
        self.prior23=[0.,0.,0.]
        self.quality=[0.]*12
        self.matched=0
        self.past23={}
        self.echo=[0.]*4
        self.score23=None
    def observe(self,k,z,i,oracle):
        o=self.old
        self.update(k,z,i)
        if o is None:return
        q=o[1-i]
        if o[3-i]!=z[3-i]:acts=[5]
        elif q//4!=z[1-i]//4:acts=[z[1-i]%4]
        else:acts=[b for b in range(6) if step(k,o,*((b,self.last)if i else(self.last,b)))[0]==z]
        if not acts:return
        label=tuple(acts)
        ident=(q,o[3-i],o[2+i],tuple(min(21,x)for x in o[4]))
        known=self.past23.get(ident)
        self.past23[ident]=label
        for t,v in enumerate((known is not None,known==label,len(acts)==1,z[1-i]==q and o[3-i]==z[3-i])):
            self.echo[t]+=v
        keys,table=oracle
        idx=locate(k,o,i,keys)
        if idx is None:return
        self.matched+=1
        for j,row in enumerate(table[idx].tolist()):
            mass=sum(row[h] for h in acts)
            val=math.log((2+mass)/258.)
            self.prior23[j]=self.prior23[j]*.975+val
            self.quality[j]+=val
            self.quality[j+3]+=(mass<16)
            self.quality[j+6]+=(mass>205)
            self.quality[j+9]+=(mass>=max(row))
        hi=max(self.prior23)
        self.prior23=[max(-45,x-hi)for x in self.prior23]
    def vector23(self,m):
        n=max(1,self.n);q=max(1,self.matched)
        return self.vector()[1:]+[self.matched/n]+[x/q for x in self.quality]+[x*.1 for x in self.prior23]+[x/n for x in self.echo]+[int(m==t)for t in (0,1,4,5,6,7,9)]
    def predict23(self,m,net):
        if self.score23 is None or self.n%4==0:
            a,b,c,d=net
            h=np.maximum(np.asarray(self.vector23(m),'f')@a+b,0)
            v=h@c+d
            p=np.exp(v-v.max())
            self.score23=(p/p.sum()).tolist()
        return self.score23

