"""Change the view of a blocked one-entrance stove, then take a freed station promptly."""
from robust import journeys
from work_invite import routes

def clear(r,k,z,i,m,t,a):
    s,q,x,y,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if r.error()<.168:return
    if m in (35,36,37,38,39):
        if r.idle<(30 if m in (35,36)else 45 if m==37 else 16 if m==38 else 24) and ts!=(0,0):
            if not getattr(r,'watch17',0)>=t:return
        m=31 if m in (35,37)else 32 if m==36 else 34
    door=next(v//4 for v,d in k.dist[k.pots[0]].items() if d==1)
    if q//4!=door:
        if getattr(r,'watch17',0)>=t:
            targets=[p for p,u in zip(k.pots,ts)if (x==5 and u==0 or x==3 and u>20)]
            if targets:
                p=min(targets,key=lambda p:k.dist[p][s])
                return k.first[p][s]
        return
    if r.idle<6 or r.held<10 or r.quiet<8:return
    if y==5 and min(ts)<=20 and r.idle<20:return
    r.watch17=t+5
    if ts==(0,0) and y==3:
        if x==1:return k.first[k.plates[0]][s]
        if x==5:
            adj=[v//4 for v in k.moves[q][:4]if v//4!=door]
            beat=r.held
            v=adj[(beat//(70 if m in (30,31,32)else 28)+int(m in (30,31,33)))%len(adj)]
            if s//4==v:return k.first[k.pots[0]][s]
            path=min((p for c,p in routes(k,s,door).items()if c//4==v),key=len,default=None)
            if path:return path[0]
    if m==30:return
    if r.idle<(15 if m in (31,33)else 9):return
    if x==9:return k.first[k.goals[0]][s]
    # Move idle inventory out of the central aisles; cycle options when
    # an entire hand change leaves the kitchen in the same state.
    targets=([c for c in k.counters if c not in it] if x!=1 else
             [*k.plates,*k.onions,*it])
    if not hasattr(r,'seen17'):r.seen17={}
    access=journeys(k,s,door)
    cand=[]
    for f in targets:
        for pos,path in access.get(f,()):
            u=8*r.seen17.get((x,f,pos),0)+len(path)
            if m in (32,34) and f in it:u-=3
            if x!=1 and len(it)>=3:continue
            cand.append((u,f,pos,path))
    if cand:
        _,f,pos,path=min(cand)
        if len(path)==1:r.seen17[x,f,pos]=r.seen17.get((x,f,pos),0)+1
        return path[0]

