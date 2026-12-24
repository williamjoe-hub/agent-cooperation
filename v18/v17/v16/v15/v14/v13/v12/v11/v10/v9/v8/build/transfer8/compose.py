"""Assemble the selected deployment module from development variants."""
from pathlib import Path
here=Path(__file__).resolve().parent
def source(p):return (here/p).read_text(encoding='utf-8-sig')
s=source('branch8.py').replace('from operator import itemgetter\n','').replace('def edges(k,z):',source('contacts.py').split('@lru_cache(16)')[0].replace('from functools import lru_cache','')+'\n@lru_cache(16)'+source('contacts.py').split('@lru_cache(16)')[1]+'\n\ndef edges(k,z,relay):\n    if relay:yield from swaps(k,z)')
s=s.replace('def graph(k,cap):','def graph(k,cap,relay):').replace('edges(k,z):','edges(k,z,relay):').replace('edges(k,state):','edges(k,state,relay):')
s=s.replace('def solve(k,z,h,opt):','def proposal(k,z,h,relay):').replace('graph(k,15500)','graph(k,19300 if relay else 15500,relay)').replace('if d<=400 and','if d<=h and').replace('len(out)<400','len(out)<h').replace('tuple(out[:400])','tuple(out[:h])')
s=s.replace('        lag=0\n','').replace('turns','turns')
s+='''
from exact import solve as primary,Team as Standard
from dynamics import encode,decode
from core import Controller

def eligible(k):
    return (not k.feed and not k.bridge and len(k.pots)==2
        and len(k.onions)==len(k.plates)==len(k.goals)==1
        and all(len(k.dist[c])==len(k.moves) for c in k.pots+k.onions+k.plates+k.goals+k.counters))

def realized(k,z,path,h,opt):
    # Include the ordinary backup after the primary schedule ends.
    ctrl=Controller(opt,True,True,0)
    n=0
    for t in range(h):
        a,b=path[t] if t<len(path) else ctrl.pair(decode(k,z,t+400-h))
        z,d=step(k,z,a,b)
        n+=d
    return n

@lru_cache(256)
def update(k,state,h,opt,path,relay):
    q=proposal(k,state,h,relay)
    if not q:return path
    if realized(k,state,q,h,opt)>realized(k,state,path,h,opt):return q
    return path

class Team(Standard):
    def pair(self,obs):
        if self.k is None:
            pair=super().pair(obs)
            self.enabled=self.start==0 and eligible(self.k)
            return pair
        t=obs["step"]-self.start
        if self.enabled and t in (1,3) and t<len(self.actions):
            z=encode(self.k,obs)
            tail=update(self.k,z,400-t,self.option,self.actions[t:],t==1)
            self.actions=self.actions[:t]+tail
        return super().pair(obs)

def solve(k,z,h,opt):
    path=primary(k,z,h,opt)
    if h!=400 or not eligible(k):return path
    for t in range(min(4,len(path))):
        if t>=len(path):break
        if t in (1,3):
            path=path[:t]+update(k,z,h-t,opt,path[t:],t==1)
        z,_=step(k,z,*path[t])
    return path
'''
(here/'transfer8.py').write_text(s,encoding='utf8')
