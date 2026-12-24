"""Count failed transits between productive interactions. Reopen blocked supply routes."""
from robust import journeys
from work_invite import routes
def detour(r,k,z,i,t,m,a):
    s,q,h,y,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
    if not hasattr(r,'tabu'):
        r.tabu={};r.flight=[];r.key=None;r.heat=0
    # A moving pot timer is progress. Repeated motion of the other cook alone isn't.
    if not r.flat:
        r.tabu.clear();r.flight=[];r.heat=0
    pos=s//4
    key=pos,h
    seen=r.tabu[key]=r.tabu.get(key,0)+1
    if min(ts)<=20 and min(ts)>0 and h==5:return
    if r.flight:
        p,x,b=r.flight.pop()
        if p==s and x==h and k.moves[s][b]//4!=q//4:return b
        r.flight=[]
    if m in (40,41,42):test=r.flat>=14 and (seen>=4 or r.freeze>=19)
    elif m in (43,44,45):test=r.flat>=24 and (seen>=5 or r.freeze>=25)
    elif m in (46,47,48):test=r.flat>=9 and (seen>=3 or r.freeze>=12)
    elif m in (49,50,51):test=(r.flat>=14 and r.overdue>=10) or (r.freeze>=25 or r.stall>=10 or r.repeat>=6)
    elif m in (52,53,54):test=r.flat>=17 and (r.repeat>=3 or r.clash>=2)
    else:test=r.flat>=25 and seen>=6
    if not test:return
    if h==9 and r.stall<3 and r.repeat<3:return
    r.heat+=1
    def commit(path):
        if not path:return
        v=s;plan=[]
        for b in path:
            plan.append((v,h,b))
            v=k.moves[v][b]
        r.flight=list(reversed(plan[1:]))
        return path[0]
    reach=journeys(k,s,q//4)
    def best(cells):
        return min(((len(path)+cost,c,p,path) for c,cost in cells for p,path in reach.get(c,())),default=None)
    def portion(items):
        v=best(items)
        if v:return v[3]
    need=max(ts)>20
    ready=min(ts)==0
    if h==9:targets=[(c,0)for c in k.goals]
    elif h==5:targets=[(c,0)for c,d in zip(k.pots,ts) if d==0]
    elif h==3:targets=[(c,4*(d-21))for c,d in zip(k.pots,ts) if d>20]
    else:
        targets=[(c,-20)for c,v in it.items()if v==9]
        if ready and (y!=5 or r.held>=18 or r.overdue>23):
            targets.extend((c,0)for c in k.plates)
            targets.extend((c,-1)for c,v in it.items()if v==5)
        if need:
            targets.extend((c,12 if ready else 0)for c in k.onions)
            targets.extend((c,11 if ready else -1)for c,v in it.items()if v==3)
    path=portion(targets)
    v=(m-40)%3
    if path and (len(path)<=3 or r.heat%4 or v==0) and (len(path)<=12 or r.repeat>=3 or r.flat>=28):
        return commit(path[:10])
    if h in (3,5) and len(it)<4 and (not targets or r.flat>=32 and r.heat%4==2):
        path=portion([(f,0)for f in k.counters if f not in it])
        if path and (len(path)<=5 or not targets):return commit(path)
    if v==1 and r.heat%3!=1 and targets:
        f=min(targets,key=lambda cf:k.dist[cf[0]][s]+cf[1])[0]
        if r.repeat<=5:return k.first[f][s]
    # Move out of an oscillating path. Choose a cell we haven't just visited.
    options=[]
    for p,path in routes(k,s,q//4).items():
        if not path or p//4==pos or len(path)>5:continue
        history=r.tabu.get((p//4,h),0)
        cost=min((k.dist[c][p]+u for c,u in targets),default=0)
        val=cost*(.5 if v==2 else 1)+len(path)*1.2+history*4
        options.append((val,p,path))
    if options:return commit(min(options)[2])
    return None
