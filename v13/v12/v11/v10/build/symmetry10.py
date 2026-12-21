"""Break tie order by searching again from a rotated or transposed kitchen."""
from functools import lru_cache
from core import kitchen
from dynamics import decode,encode
from transfer8 import proposal,realized,eligible
from handoff8 import Team as Original

def transform(k,z,t,mirror):
    o=decode(k,z,t)
    if mirror:
        grid=[row[::-1] for row in o['objects'][::-1]]
        timers=[row[::-1] for row in o['pot_timers'][::-1]]
        swap=(1,0,3,2,4,5)
    else:
        grid=list(zip(*o['objects']))
        timers=list(zip(*o['pot_timers']))
        swap=(3,2,1,0,4,5)
    o['objects']=grid;o['pot_timers']=timers
    for p in o['players']:
        x,y=p['position']
        p['position']=(len(grid[0])-1-x,len(grid)-1-y) if mirror else (y,x)
        p['direction']=swap[p['direction']]
    u=kitchen(o)
    return u,encode(u,o),swap

@lru_cache(192)
def upgrade(k,z,h,opt,path,mirror,relay):
    u,v,swap=transform(k,z,400-h,mirror)
    q=proposal(u,v,h,relay)
    if not q:return path
    result=tuple((swap[a],swap[b])for a,b in q)
    if realized(k,z,result,h,opt)>realized(k,z,path,h,opt):return result
    return path

class Team(Original):
    def pair(self,obs):
        if self.k is not None and self.start==0 and obs['step'] in (5,7) and len(self.actions)>obs['step'] and eligible(self.k):
            t=obs['step']
            tail=upgrade(self.k,encode(self.k,obs),400-t,self.option,self.actions[t:],t==7,True)
            self.actions=self.actions[:t]+tail
        return super().pair(obs)
