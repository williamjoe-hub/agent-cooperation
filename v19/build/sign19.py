"""Discriminate unnecessary motions from goal-directed movement with a sample of observed steps."""
from tasks18 import Journal
from dynamics import step
from cross import predict
import numpy as np
class Record(Journal):
    def __init__(self):
        super().__init__()
        self.sums=[0]*15
    def update(self,k,z,i):
        o=self.old
        e=sum(self.mistake)
        super().update(k,z,i)
        if o is None:return
        q,u=o[1-i],z[1-i]
        x,y=o[3-i],z[3-i]
        h=q//4==u//4
        moved=x!=y
        swap=o[5]!=z[5]
        face=q%4
        front=q//4+(-k.w,k.w,1,-1)[face]
        messy=(sum(self.mistake)-e==3)
        ready=min(o[4])==0
        xpot=x==3 and max(o[4])>20
        forced=h and not moved and any(v//4==o[i]//4 for v in k.moves[q][:4])
        wasted=h and u==q and not moved and not forced and (x!=5 or ready)
        drift=not h and ((u%4)^1)==face
        flags=(moved,h,swap and moved,drift,wasted,forced,messy,messy and not h,
            messy and xpot,messy and x==1,x==5,x==3,ready and x==5,moved and front in k.pots,
            not h and q%4!=u%4)
        self.sums=[a+int(b)for a,b in zip(self.sums,flags)]
    def summary(self):
        return [self.error()]+[a/max(1,self.n)for a in self.sums]
    def estimate(self,model):
        return float(np.dot([1.]+self.summary(),model))

