"""Episode-local action evidence, trained on trajectories from three different families."""
from sign19 import Record
from cross import predict
import numpy as np
class Belief(Record):
    def __init__(self):
        super().__init__()
        self.counters=[0]*22
        self.previous=None
        self.clan=0
        self.score=np.zeros(3)
    def update(self,k,z,i):
        o=self.old
        super().update(k,z,i)
        if o is None:return
        p,q=o[1-i],z[1-i]
        v,w=o[3-i],z[3-i]
        changed=v!=w
        moving=p//4!=q//4
        match=False
        if v==1:
            go=k.onions+k.plates
        elif v==9:go=k.goals
        else:go=k.pots
        if moving or q!=p or changed:
            a=5 if changed else q%4
            match=any(k.first[f][p]==a for f in go)
        goal=min(k.dist[f][p] for f in go)
        after=min(k.dist[f][q] for f in go)
        stuck=p==q and not changed
        fc=(self.previous==z[1-i]//4 and moving)
        steps=(match, moving and not match,not match and changed,fc,stuck and goal==1,stuck and goal>1,
               goal>after,goal<after,(q%4)^1==p%4 and moving,
               v==1 and match,v==3 and match,v==5 and match,v==9 and match,
               moving and q%4==p%4,not moving and q!=p and not match,changed and o[5]!=z[5],
               w==5 and v==1 and min(z[4])>20,w==3 and v==1 and min(z[4])<=20,
               self.held>13,self.idle>=4,self.clash>0,stuck and self.clash==0 and v!=5)
        self.counters=[a+b for a,b in zip(self.counters,steps)]
        self.previous=p//4
    def vector(self):
        n=max(self.n,1)
        return [1.]+self.summary()+[x/n for x in self.counters]+[x/n for x in sorted(self.mistake)]+[1./(n+1)**.5]
    def infer(self,coef):
        if self.n and (self.n<25 or self.n%6==0):
            self.score=np.dot(self.vector(),coef)
            self.clan=int(self.score.argmax())
        return self.clan

