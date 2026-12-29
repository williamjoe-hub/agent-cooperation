"""Evaluate further coordinated continuations only while both cooks agree."""
from functools import lru_cache
from line25 import Factory
from pick25 import propose
from dynamics import encode
from supply25 import Team as Prior
from cadence24 import layout,second_layout

FIRST=13
PERIOD=8
LIMIT=560000

@lru_cache(1)
def workshop(k,which):
    variants=propose(k)
    if which>=len(variants):return None
    return Factory(k,dict(variants[which]),cap=LIMIT)

def warm(net,stage):
    if net.failed or net.ready:return
    if stage<6:
        goals=(50000,145000,250000,360000,470000,LIMIT)
        q=goals[stage]-len(net.rank)
        if q>0:net.expand(q)
    elif stage==6:
        if net.table is None:net.prepare()
        if not net.failed and net.solved<11:net.solve(11-net.solved)
    elif stage==7:net.solve(31)


class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if t<FIRST or t>=FIRST+6*PERIOD or not getattr(self,'future',None):
            return super().pair(obs)
        if t==13:layout.cache_clear()
        if t==21:second_layout.cache_clear()
        actual=super().pair(obs)
        if t>=len(self.actions):return actual
        which,stage=divmod(t-FIRST,PERIOD)
        net=workshop(self.k,which)
        if net is None:return actual
        warm(net,stage)
        if stage==PERIOD-1 and net.ready:
            old=self.actions[t:]
            new=net.improve(encode(self.k,obs),old,400-t,self.option)
            if new is not old:
                self.actions=self.actions[:t]+new
                return list(self.actions[t])
        return actual

