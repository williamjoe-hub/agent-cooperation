"""Apply a continuation only after comparing against both incumbent passes."""
from functools import lru_cache
from relayline25 import Factory
from select25 import propose
from dynamics import encode,step
from supply25 import Team as Prior
from cadence24 import layout,second_layout,improve,warm as oldwarm

FIRST=9
PERIOD=8
LIMIT=520000

@lru_cache(1)
def workshop(k,which):
    variants=propose(k)
    if which>=len(variants):return None
    setting,limit=variants[which]
    return Factory(k,dict(setting),cap=LIMIT,maxslots=limit)

def warm(net,stage):
    if net.failed or net.ready:return
    goals=(35000,110000,195000,275000,385000,LIMIT)
    q=goals[min(5,stage)]-len(net.rank)
    if q>0:net.expand(q)
    if stage>=6 and not net.failed and net.table is None:net.prepare()
    if stage==6 and not net.failed and net.solved<11:net.solve(11-net.solved)
    if stage==7:net.solve(31)


def forecast(k,obs,actions,opt,plan):
    if len(actions)<=20:return actions
    z=encode(k,obs)
    for a,b in actions[obs['step']:20]:
        z,_=step(k,z,a,b)
    plan.finish()
    new=improve(plan,z,actions[20:],380,opt)
    return actions[:20]+new


class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if t<FIRST or not getattr(self,'future',None) or t>=FIRST+4*PERIOD:
            return super().pair(obs)
        if t<=12:
            pair=super().pair(obs)
        elif t>24:
            pair=super().pair(obs)
        elif t<len(self.actions):
            pair=list(self.actions[t])
        else:return self.backup.pair(obs)
        if t==13:layout.cache_clear()
        if t==17:second_layout.cache_clear()
        if t>=len(self.actions):return pair
        if 10<=t<=16:
            older=second_layout(self.k)
            if older is not None:
                if t<16:
                    oldwarm(older,(9000,24000,36000,60000,88000,-1)[t-10])
                else:
                    self.actions=forecast(self.k,obs,self.actions,self.option,older)
        which,stage=divmod(t-FIRST,PERIOD)
        net=workshop(self.k,which)
        if net is None:return pair
        warm(net,stage)
        if stage==PERIOD-1 and net.ready:
            old=self.actions[t:]
            new=net.improve(encode(self.k,obs),old,400-t,self.option)
            if new is not old:
                self.actions=self.actions[:t]+new
                return list(self.actions[t])
        return pair

