"""Give cooks an earlier opportunity to share one or two counters.
Everything in the route graph is computed from the current kitchen geometry.
"""
from functools import lru_cache
from dynamics import encode
from pick2 import propose

@lru_cache(8)
def order(k,version):
    specs=propose(k)
    if not specs:return ()
    shared=any(sum(v==1 for v in k.dist[c].values())>1 for c in k.counters)
    primary=0
    if not shared:
        primary=next((j for j,(sites,cap) in enumerate(specs) if all(flag==8 for c,flag in sites)),0)
    elif not k.ring and all(flag==4 for c,flag in specs[0][0]):
        if version!=1:
            primary=next((j for j,(sites,cap) in enumerate(specs) if any(flag&2 for _,flag in sites) and any(flag&4 for _,flag in sites)),0)
    return (primary,)+tuple(j for j in range(len(specs))if j!=primary)
def prepare(team,o,result,workshop,version):
    t=o['step']
    if not 2<=t<=10 or not getattr(team,'future',None) or len(team.actions)<=t:return result
    k=team.k;ids=order(k,version)
    if not ids:return result
    # Match the staged graph schedule for every agent in the batch.
    j=ids[0]
    net=workshop(k,j)
    if net is None or net.failed:return result
    stage=t-2
    if not net.ready:
        upper=(57000,127000,200000,274000,342000,375000,397000,397000,397000)[stage]
        if not net.closed and upper>len(net.rank):
            net.expand(upper-len(net.rank))
        if not net.closed or net.failed:return result
        if net.table is None:net.prepare()
        if net.failed:return result
        if len(net.rank)>334000 and stage<6:return result
        layers=(1,4,8,13,17,21,24,27,31)[stage]
        if net.solved<layers:net.solve(layers-net.solved)
    if net.ready and not getattr(team,'sail30',False):
        team.sail30=True
        old=team.actions[t:]
        new=net.improve(encode(k,o),old,400-t,team.option)
        if new is not old:
            team.actions=team.actions[:t]+new
            return list(team.actions[t])
    return result

