"""Probe stabilizing sidesteps when two routes lead into the same aisle."""
from functools import lru_cache
from serve9 import connected
@lru_cache(256)
def accepts(k):
    if not connected(k) or k.ring or len(k.pots)!=2:return False
    axes=zip(*(divmod(c,k.w) for c in k.floor))
    return any(axis.count(t)==1 for axis in axes for t in range(min(axis)+1,max(axis)))
@lru_cache(8192)
def forecast(k,s,goal):
    p=[s//4]
    for _ in range(14):
        a=k.first[goal][s]
        if a>=4:break
        s=k.moves[s][a]
        if p[-1]==s//4:break
        p.append(s//4)
    return tuple(p)
@lru_cache(8192)
def avoid(k,x,route):
    queue=[(x,())]
    seen={route[0],x}
    for c,path in queue:
        if c not in route:return path
        if len(path)>7:break
        for a,d in enumerate((-k.w,k.w,1,-1)):
            v=c+d
            if v in k.floor and v not in seen:
                seen.add(v)
                queue.append((v,path+((c,a),)))
    return None

def target(k,z,i):
    s,q,u,v=z[i],z[1-i],z[2+i],z[3-i]
    t=z[4]
    if v==9:return k.goals[0]
    if v==3:
        ps=[p for p,r in zip(k.pots,t) if r>20]
        if ps:return min(ps,key=lambda p:k.dist[p][q]+2*(t[k.pots.index(p)]-21))
    if v==5:
        ps=[p for p,r in zip(k.pots,t) if r<=20]
        if ps:return min(ps,key=lambda p:k.dist[p][q]+.7*t[k.pots.index(p)])
    if v==1:
        if min(t)<8 and u!=5:return k.plates[0]
        if max(t)>20:return k.onions[0]

def yield_to_peer(a,z,h,b,grade):
    k,i=a.k,a.i
    x,q,u,v=z[i]//4,z[1-i],z[2+i],z[3-i]
    y=q//4
    pos=x,y
    old=getattr(a,'held12',None)
    a.held12=z[2:4]
    if old!=a.held12:
        a.memory12=[]
        a.moveout12=None
    hist=a.memory12
    repeat=pos in hist
    hist.append(pos)
    if len(hist)>8:hist.pop(0)
    route=a.moveout12
    if route:
        plan,p,stop=route
        if plan and plan[-1][0]==x and k.moves[z[i]][plan[-1][1]]//4!=y:
            return plan.pop()[1]
        a.moveout12=None
        if not plan and h>stop and y in p:
            a.moveout12=route
            if k.moves[z[i]][b]//4 in p:return 4
            return None
    if b==5 or getattr(a,'lastret12',999)<h:return None
    if grade==1 and not repeat:return None
    if grade==4 and (not repeat or len(hist)<6):return None
    if grade==5 and (not repeat or len(hist)<8 or u==9):return None
    if grade==2 and not (repeat or len(hist)>=6 and v!=1):return None
    if grade==3 and not (repeat or v in (5,9) and u not in (5,9)):return None
    if len(hist)<3 or (u==9 and not repeat):return None
    if abs(x%k.w-y%k.w)+abs(x//k.w-y//k.w)>3:return None
    goal=target(k,z,i)
    if goal is None:return None
    p=forecast(k,q,goal)
    if len(p)<2:return None
    nxt=k.moves[z[i]][b]//4
    if x not in p[:4] and nxt not in p[:3]:return None
    if x in p and nxt not in p:return None
    if x not in p and nxt==p[0]:return None
    plan=avoid(k,x,p)
    if plan is None:return None
    if len(plan)>2 and (u==9 and not repeat):return None
    steps=list(reversed(plan))
    a.moveout12=steps,p[:max(3,len(steps)+3)],h-len(steps)-3
    a.lastret12=h-len(steps)-7
    return steps.pop()[1] if steps else 4

def apply(a,z,h,b,mode):
    if not a.unseen or not accepts(a.k) or a.acc<12 or min(a.scores)<.14*a.acc:return None
    return yield_to_peer(a,z,h,b,mode)

