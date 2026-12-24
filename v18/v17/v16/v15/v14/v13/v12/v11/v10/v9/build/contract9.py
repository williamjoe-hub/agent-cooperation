"""Plan only to the partner's next observable interaction. Revalue future work conservatively."""
from functools import lru_cache
from cross import serve,predict,retreat
from dynamics import step
from service8 import anticipate
from rolling9 import forecast,eligible
from team import _route

@lru_cache(4096)
def dest(k,s,h,ts,items):
    d=k.dist
    need=any(t>20 for t in ts)
    active=min(ts)<=20
    if h==9:return k.goals
    if h==3:
        goals=tuple(p for p,t in zip(k.pots,ts) if t>20)
        if goals:return goals
        if not active:return ()
        targets=sorted([c for c in k.counters if c not in dict(items)],key=lambda c:d[c][s]+.45*min(k.link[c,p]for p in k.pots))
        return tuple(targets[:2])
    if h==5:
        goals=tuple(p for p,t in zip(k.pots,ts) if t<=21)
        if goals:return goals
        return (min([c for c in k.counters if c not in dict(items)],key=lambda c:d[c][s],default=None),)
    goals=[]
    for a,sites in ((3,k.onions),(5,k.plates),(9,())):
        if a==5 and min(ts)>21:continue
        if a==3 and not need and min(ts)>10:continue
        locs=sites+tuple(c for c,v in items if v==a)
        if not locs:continue
        ranks=[]
        for c in locs:
            if a==9:rank=d[c][s]
            else:
                options=[k.link[c,p] for p,t in zip(k.pots,ts) if (a==3 and t>20 or a==5 and t<=20)]
                rank=d[c][s]+.65*min(options,default=0)
            ranks.append((rank,c))
        ranks.sort()
        goals.extend(c for r,c in ranks[:2] if r<=ranks[0][0]+3)
    return tuple(goals)

@lru_cache(45000)
def walk(k,z,i,model,c,limit):
    path=[]
    j=1-i
    h=z[i+2]
    policy=k.first[c] if c is not None else None
    if h==5 and c in k.pots:policy=serve(k,c,z[i],z[4][k.pots.index(c)])
    wait=0
    blocked=None;count=0
    changes=0
    for depth in range(limit):
        s,p=z[i],z[j]
        a=policy[s] if policy is not None else 4
        b=forecast(k,z,j,model)
        nxt=k.moves[p][b]//4
        if a<4:
            if blocked is not None:
                det=k.detour(s,blocked,c)
                if det>=0:a=det
            to=k.moves[s][a]//4
            if to==nxt or to==p//4 and nxt==s//4:
                block=nxt if nxt!=s//4 else p//4
                det=k.detour(s,block,c)
                if det>=0:
                    a=det;blocked=block
                elif k.moves[p][b]//4==s//4:a=retreat(k,s,p//4)
                else:a=4
        path.append((z,a))
        u,d=step(k,z,*((b,a) if i else (a,b)))
        count+=d
        if z[j+2]!=u[j+2]:changes+=1
        wait=wait+1 if u[i]==s else 0
        z=u
        if z[i+2]!=h:break
        if wait>=3 and not (c in k.pots and h==5 and min(z[4])<=20):break
    return z,count,tuple(path),changes

@lru_cache(8192)
def rates(k,s,g):
    return min(k.dist[c][s] for c in g)
def estimate(k,z,i):
    ts=z[4]
    gl=0.
    for p,t in zip(k.pots,ts):
        gl+=(23-t)*.191 if t>20 else .580+(20-t)*.009
        if t<23:gl-=.006*min(k.link[p,x]for x in k.goals)
    for j in (i,1-i):
        s=z[j];h=z[j+2]
        size=1 if j==i else .56
        if h==3:
            gl+=size*(.160-.012*min((k.dist[p][s] for p,t in zip(k.pots,ts) if t>20),default=13))
        elif h==5:
            gl+=size*(.12-.007*min((max(k.dist[p][s],t+1)for p,t in zip(k.pots,ts) if t<=20),default=23))
        elif h==9:gl+=.946-.018*rates(k,s,k.goals)
        elif h==1:
            near=rates(k,s,k.onions)
            if min(ts)<=20:near=min(near,rates(k,s,k.plates))
            gl-=size*.009*near
    return gl+.018*len(z[5])

@lru_cache(6144)
def plan(k,z,i,m,h,option):
    limit=68
    end=h<=limit
    h=min(h,limit)
    beam=[(0,z,0,0,0,(),0)]
    records={}
    win=-100
    result=()
    for layer in range(16):
        nexts={}
        for val,old,S,t,ac,path,area in beam:
            ml=m if (option==0 or ac<2 or option==2 and ac<4) else 9
            for target in dest(k,old[i],old[i+2],old[4],old[5]) or (None,):
                y,d,leg,changed=walk(k,old,i,ml,target,min(23,h-t))
                dt=t+len(leg)
                if not leg:continue
                if records.get((y,d+S),999)<=dt:continue
                records[(y,d+S)]=dt
                if y[i+2]==old[i+2] and not changed and dt<h:continue
                value=estimate(k,y,i)
                additional=area+(h-dt)*d
                timecost=.033 if option!=3 else .027
                score=S+d+value-timecost*dt+.002*additional
                first=path or leg
                # Also compare schedules at deliveries rather than waiting to the horizon.
                v=S+d+(.115 if end else .79)*value+.0015*additional
                if dt==h or d or dt>=h-6:
                    objective=v+(.0 if end else timecost*.63)*(h-dt)
                    if objective>win:
                        win=objective;result=first
                if dt<h:
                    if y not in nexts or score>nexts[y][0]:
                        nexts[y]=(score,y,S+d,dt,ac+changed,first,additional)
        if not nexts:break
        beam=sorted(nexts.values(),key=lambda r:-r[0])[:7]
    if not result and beam:result=beam[0][5]
    return result
def act(actor,z,rem,kind):
    k=actor.k;i=actor.i;j=1-i
    if not eligible(k) or actor.acc<10:return None
    if not hasattr(actor,'loss9'):
        actor.loss9=[0.]*6;actor.count9=0;actor.previous9=None;actor.track9=[];actor.visits9=0
    old=actor.previous9
    if old is not None:
        for m in range(6):
            b=anticipate(k,old,j,m)
            v,r=step(k,old,*((b,actor.last) if i else (actor.last,b)))
            actor.loss9[m]=.982*actor.loss9[m]+int(v[j]!=z[j] or v[j+2]!=z[j+2])
        actor.count9=.982*actor.count9+1
    actor.previous9=z
    if actor.count9<7:return None
    g=min(range(3),key=actor.scores.__getitem__)
    h=min(range(6),key=actor.loss9.__getitem__)
    if actor.scores[g]/actor.acc<.16:return None
    model=h+3
    if actor.generic.wait>=21 or actor.visits[z]>3:
        actor.track9=[]
        return None
    if actor.track9:
        u,a=actor.track9[-1]
        if z!=u and (u[i]!=z[i] or u[2:]!=z[2:] or k.moves[z[i]][a]//4==z[j]//4):actor.track9.clear()
    if not actor.track9:
        actor.track9=list(reversed(plan(k,z,i,model,min(rem,69),kind-20)))
    if actor.track9:
        actor.visits9+=1
        return actor.track9.pop()[1]
