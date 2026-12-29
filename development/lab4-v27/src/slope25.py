"""Apply a continuation only after comparing against both incumbent passes."""
from functools import lru_cache
from packed25 import Factory
from pick2 import propose
from dynamics import encode,step
from supply25 import Team as Prior
from cadence24 import layout,second_layout,improve,warm as oldwarm

FIRST=13
PERIOD=8
LIMIT=520000

@lru_cache(32)
def start(k):
    sites=k.onions+k.plates+k.goals+k.pots
    scale=sum(sum(d==1 for d in k.dist[c].values())for c in sites)
    # Small temporal graphs finish sooner, even on a narrow corridor.
    return 17 if scale==5 or k.ring and scale<=6 else 20

@lru_cache(1)
def workshop(k,which):
    variants=propose(k)
    if which>=len(variants):return None
    setting,limit=variants[which]
    cap=360000 if not which and start(k)==17 else LIMIT
    return Factory(k,dict(setting),cap=cap,maxslots=limit)

def warm(net, stage):
    if net.failed or net.ready:
        return
    limits = (44000, 120000, 204000, 296000, 389000, 482000, LIMIT, LIMIT)
    if net.cap < LIMIT:
        limits = (0, 0, 0, 72000, 160000, 254000, 360000, 360000)
    amount = limits[stage] - len(net.rank)
    if amount > 0 and not net.closed:
        net.expand(amount)
    if net.closed and not net.failed:
        if net.table is None:
            net.prepare()
        layers = (2, 4, 6, 8, 10, 12, 15, 31)[stage]
        if net.solved < layers:
            net.solve(layers - net.solved)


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
        if t < FIRST or not getattr(self, 'future', None):
            result = super().pair(obs)
            if 4 <= t <= 12 and getattr(self, 'future', None) and start(self.k) == 17:
                # Stagger the second graph before the first two graphs overlap.
                total = (2800, 7100, 9400, 12600, 15800, 18500, 21900, 25300, 34800)[t - 4]
                plan = second_layout(self.k)
                if plan is not None:
                    plan.advance(total)
            return result
        due=start(self.k)
        if t==FIRST:layout.cache_clear()
        if t==due+1:second_layout.cache_clear()
        if t==due+17:workshop.cache_clear()
        if t>due+16:return super().pair(obs)
        if t>=len(self.actions):return self.backup.pair(obs)
        if t<=due:
            plan=second_layout(self.k)
            if plan is not None:
                if t<due:
                    amounts=(49000,67000,85500,-1) if due==17 else (7000,22000,39000,56000,74000,90000,-1)
                    oldwarm(plan,amounts[t-FIRST])
                else:
                    self.actions=forecast(self.k,obs,self.actions,self.option,plan)
        which,stage=divmod(t-due+7,PERIOD)
        net=workshop(self.k,which)
        if net is not None:
            warm(net,stage)
            if stage==7 and net.ready:
                old=self.actions[t:]
                new=net.improve(encode(self.k,obs),old,400-t,self.option)
                if new is not old:self.actions=self.actions[:t]+new
        return list(self.actions[t])

