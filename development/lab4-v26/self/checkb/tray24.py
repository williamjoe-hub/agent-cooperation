"""First response to prepared meals left on a counter. All mutable state is per episode."""
from functools import lru_cache
from dynamics import encode
from robust import journeys

@lru_cache(32768)
def take(k, pose, target, block):
    paths=journeys(k,pose,block)
    return min(((len(a)+len(b),a[0],len(a)) for face,a in paths.get(target,())
        for g in k.goals for _,b in journeys(k,face,block).get(g,())),default=(999,4,999))

@lru_cache(16384)
def fast(k, pose, carried, timers, loose, block):
    food=tuple(c for c,h in loose if h==9)
    if carried==9:
        return min(((len(a),a[0],0,-1)for g in k.goals for _,a in journeys(k,pose,block).get(g,())),default=(999,4,999,-1))
    if carried==1:
        return min(((*take(k,pose,c,block),c)for c in food),default=(999,4,999,-1))
    empty=tuple(c for c in k.counters if c not in dict(loose))
    pots=tuple(c for c,t in zip(k.pots,timers) if t>20 and carried==3)
    best=(999,4,999,-1)
    paths=journeys(k,pose,block)
    for slot in pots+empty:
        for face,actions in paths.get(slot,()):
            if len(actions)>=best[0]:break
            fee=len(actions)+(0 if slot in pots else 1.8)
            for c in food:
                length,_,pick=take(k,face,c,block)
                best=min(best,(fee+length,actions[0],len(actions)+pick,c))
    return best

def choose(e,obs,mode=0):
    i=e.role;k=e.k
    if not any(obs["objects"][c//k.w][c%k.w]==9 for c in k.counters):return
    z=encode(k,obs);s=z[i];q=z[1-i];h=z[2+i];v=z[3-i]
    it=z[5];ts=z[4];r=obs['remaining'];t=obs['step']
    if h==9:return
    if h!=1:
        if mode==1:return
        if h==5 and min(ts)<=3 and r>14:return
    if not hasattr(e,"carry24"):
        e.carry24=[None,0,0,-1]
    a,b,turn,sleep=e.carry24
    b=b+1 if a==(s,h) and t==turn+1 else 0
    if b>=4:sleep=t+6
    e.carry24=[(s,h),b,t,sleep]
    if t<sleep:return
    block=q//4
    n,move,tr,c=fast(k,s,h,ts,it,-1)
    if n>r+2:return
    if mode==2 and v==1 and (q in k.dist[c]) and k.dist[c][q]+1<tr:return
    if k.moves[s][move]//4==block:
        u=fast(k,s,h,ts,it,block)
        if u[0]>r+2 or u[0]>n+5:return
        move=u[1]
    e.response.reset_motion()
    e.exchange.clear()
    return move

