"""Find a passing place on our side of a blocked doorway and wait for the other cook."""
from robust import journeys
from work_invite import routes
def passby(k,z,i,t,r,m):
    s,q,h,y,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if not hasattr(r,'go18'):
        r.go18=[];r.vis18={};r.count18=0
    if not r.flat:r.vis18.clear()
    p=s//4
    count=r.vis18[p]=1+r.vis18.get(p,0)
    if r.go18:
        u,x,b=r.go18.pop()
        if s==u and x==h and k.moves[s][b]//4!=q//4:return b
        r.go18=[]
    if r.flat< (23 if m<5 else 14) or (count<3 and r.freeze<19):return
    reachable=journeys(k,s,q//4)
    def follow(path):
        u=s;queue=[]
        for a in path:
            queue.append((u,h,a))
            u=k.moves[u][a]
        r.go18=list(reversed(queue[1:]))
        return path[0]
    def pick(cells):
        return min(((len(path)+cost,path)for f,cost in cells for _,path in reachable.get(f,())),default=None)
    ready=min(ts)==0
    if h==1:
        if ready and (y!=5 or r.held>=24):
            target=[(c,0)for c in k.plates]+[(c,0) for c,v in it.items()if v==5]
        else:target=[(c,0)for c in k.onions]+[(c,-1)for c,v in it.items()if v==3]
        target.extend((c,-30)for c,v in it.items()if v==9)
    elif h==3:target=[(c,(u-21)*3) for c,u in zip(k.pots,ts)if u>20]
    elif h==5:target=[(c,0) for c,u in zip(k.pots,ts) if u==0]
    else:target=[(c,0) for c in k.goals]
    route=pick(target)
    if route and (len(route[1])<=11 or r.flat>=40):
        if r.flat>=46 and h==1 and len(route[1])<=2 and r.held<10:return
        return follow(route[1])
    if h in (3,5) and (not target or ready and h==3 and r.held>=24 and r.overdue>20) and len(it)<4:
        path=pick([(c,0)for c in k.counters if c not in it])
        if path:return follow(path[1])
    if not target:return
    r.count18+=1
    v=(m-1)%4
    if v==1 and r.count18%3==0:
        return
    # Reach an area with two ways out, far enough from the one-cell cut.
    opts=[]
    for u,path in routes(k,s,q//4).items():
        c=u//4
        if c==p or len(path)>10 or c==q//4:continue
        exits=sum(a//4!=c for a in k.moves[u][:4])
        dist=min(k.dist[f][u] for f,cost in target)
        score=6*min(3,exits)-len(path)-3*r.vis18.get(c,0)
        if v==1:score+=.5*dist
        if v==2:score+=len(path)*1.5
        if v==3:score-=dist*.4
        opts.append((score,c,path))
    if opts:
        path=max(opts)[2]
        return follow(path+(4,)*(2 if v in (0,1)else 0))

