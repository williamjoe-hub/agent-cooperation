"""Reuse the event graph from both sides after a confirmed joint prefix."""
from handoff8 import Team as Original
from transfer8 import eligible,proposal,realized
from dynamics import encode
from functools import lru_cache

@lru_cache(128)
def dual(k,z,h,opt,path):
    other=(z[1],z[0],z[3],z[2],z[4],z[5])
    best=realized(k,z,path,h,opt)
    for relay in (True,False):
        raw=proposal(k,other,h,relay)
        if raw:
            swapped=tuple((b,a) for a,b in raw)
            r=realized(k,z,swapped,h,opt)
            if r>best:
                path=swapped;best=r
    return path

class Team(Original):
    def pair(self,obs):
        if (self.k is not None and self.start==0 and obs['step']==5 and
            len(self.actions)>5 and eligible(self.k)):
            self.actions=self.actions[:5]+dual(self.k,encode(self.k,obs),395,self.option,self.actions[5:])
        return super().pair(obs)

