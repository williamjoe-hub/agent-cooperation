"""Extra graph passes. Each candidate must strictly beat the remaining joint schedule."""
from functools import lru_cache
from packed25 import Factory
from dynamics import encode
from whittle30 import select,sides
class Yard(Factory):
    def __init__(self,k,layout,capacity):
        super().__init__(k,layout,food=2,dishes=1,early=21,maxslots=capacity,cap=398000)
        self.allowed={}
        for j,c in enumerate(layout):
            faces=[s for s,v in k.dist[c].items()if v==1]
            for pose,s in zip(self.at[5+j],faces):
                put,get=sides(k,s,c,layout[c])
                self.allowed[pose]=(18+2*j,put,get)
    def tasks(self,material):
        rank,batch=super().tasks(material)
        result=[]
        for row in batch:
            info=self.allowed.get(row[0]%self.n)
            if info is not None:
                shift,put,get=info
                before=(material>>shift)&3
                after=(row[2]>>shift)&3
                if not ((get if before else put)&(1<<(before or after))):continue
            result.append(row)
        self.jobs[material]=(rank,result)
        return rank,result

@lru_cache(28)
def schedule(k):
    shared=[c for c in k.counters if sum(v==1 for v in k.dist[c].values())>1]
    multi=not k.ring and len(set(c%k.w for c in shared))>1
    if k.ring:keys=('wide','trio')
    elif not shared:keys=('wide','soups')
    elif multi:keys=('buffer','top')
    else:keys=('top','doubles')
    menu=select(k)
    return tuple(menu[g] for g in keys if g in menu)
@lru_cache(1)
def graph(k,j):
    plans=schedule(k)
    if j>=len(plans):return None
    layout,limit=plans[j]
    return Yard(k,dict(layout),limit)
def enhance(team,obs,result,mode):
    t=int(obs['step'])
    if not getattr(team,'future',None) or len(team.actions)<=t:return result
    if mode==0:starts=(2,38)
    elif mode==1:starts=(38,48)
    else:starts=(2,13)
    if t==starts[-1]+10:
        graph.cache_clear()
        return result
    if t<starts[0]:return result
    j=int(t>=starts[1])
    stage=t-starts[j]
    if stage>=10:return result
    instance=graph(team.k,j)
    if instance is None or instance.failed:return result
    if not instance.ready:
        high=(46000,103000,164000,222000,282000,344000,398000,398000,398000,398000)[stage]
        if not instance.closed and len(instance.rank)<high:instance.expand(high-len(instance.rank))
        if instance.failed or not instance.closed:return result
        if instance.table is None:instance.prepare()
        if instance.failed:return result
        limit=(1,4,7,10,13,16,18,21,25,31)[stage]
        if instance.solved<limit:instance.solve(limit-instance.solved)
    if instance.ready and getattr(team,'yard30',-1)!=j:
        team.yard30=j
        old=team.actions[t:]
        path=instance.improve(encode(team.k,obs),old,400-t,team.option)
        if path is not old:
            team.actions=team.actions[:t]+path
            return list(team.actions[t])
    return result
