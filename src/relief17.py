"""Re-plan around a blocked worker. Keep a record of rejected shelf placements."""
from robust import journeys
def bypass(r,k,z,i,t,mode):
    s,q,x,y,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],dict(z[5])
    if r.held<=1:
        r.recover=False
        r.reject={}
    if mode>=4:
        if r.held<(19 if mode in (4,6) else 31) or r.error()<.18:return
        if (r.freeze<14 and r.idle<11 and r.held<40) or r.quiet<8:return
        if mode in (6,7) and min(ts)>6:return
        if x==9 or y==9:return
        block=q//4
        if getattr(r,'blocked',None)!=block:r.agenda=[]
        r.blocked=block
        if not getattr(r,'agenda',None) or r.agenda[0][0]!=z:
            r.agenda=[]
            from dynamics import step
            from robust import alone
            accessible=journeys(k,s,block)
            if not (any(c in accessible for c in k.pots) and any(c in accessible for c in k.goals)):return
            if not (any(c in accessible for c in k.plates) or x==5):return
            if x==3 and min(ts)<=7 and max(ts)<=20:
                targets=[(len(path)+min(k.dist[p].get(u,200)for p in k.plates),path) for c in k.counters if c not in it for u,path in accessible.get(c,())]
                if targets:return min(targets)[1][0]
            if r.held<getattr(r,'stop',0) and r.held>19:return
            plan=alone(k,block,(s,x,ts,z[5]),min(400-t,53))
            if not plan:
                r.stop=r.held+10
                return
            for act in plan:
                r.agenda.append((z,act))
                z,done=step(k,z,*((4,act) if i else (act,4)))
                if done:break
        if r.agenda:return r.agenda.pop(0)[1]
        return
    stuck=r.held>=(19 if mode==1 else 28 if mode==2 else 15)
    if not getattr(r,'recover',False):
        if not stuck or (r.quiet<7 and r.held<31) or r.error()<.165:return
        if r.freeze<11 and r.idle<7 and r.held<34:return
        r.recover=True
        r.reject={}
    if r.held<=1:return
    reach=journeys(k,s,q//4)
    paths={c:min(v,key=lambda p:len(p[1])) for c,v in reach.items()}
    pots=[(c,d)for c,d in zip(k.pots,ts) if c in paths]
    fresh=[c for c,d in pots if d>20]
    hot=[c for c,d in pots if d<=20]
    wait=dict(pots)
    def choose(opts):
        if opts:
            return paths[min(opts)[1]][1][0]
    def dist(c):return len(paths[c][1])
    def take(cells):return [(dist(c),c)for c in cells if c in paths]
    def chain(src,dst):
        return min((dist(f)+k.dist[d].get(paths[f][0],80),f)for f in src if f in paths for d in dst) if any(f in paths for f in src) and dst else (999,None)
    if x==9:
        return choose(take(k.goals))
    if x==5 and hot:
        return choose([(max(dist(c),wait[c]+1),c) for c in hot])
    if x==3 and fresh:
        return choose([(dist(c)+4*(wait[c]-21),c) for c in fresh])
    if x==1:
        food=take(c for c,h in it.items()if h==9)
        if food:return choose(food)
        plate=chain([*k.plates,*(c for c,h in it.items()if h==5)],hot)
        onion=chain([*k.onions,*(c for c,h in it.items()if h==3)],fresh)
        if plate[1] and (not onion[1] or min(wait[c] for c in hot)<plate[0]+5):return paths[plate[1]][1][0]
        if onion[1]:return paths[onion[1]][1][0]
    # No reachable work with this inventory. Change it once, then reassess.
    candidates=[]
    if x==1:
        targets=(*it,*k.plates,*k.onions)
    else:
        targets=tuple(c for c in k.counters if c not in it)
    for c in targets:
        for pose,path in reach.get(c,()):
            penalty=10*r.reject.get((x,c,pose),0)
            need=(x==1 and (c in k.plates and min(ts)<=20 or c in k.onions and max(ts)>20))
            if c in it:penalty-=3
            if need:penalty-=2
            candidates.append((penalty+len(path),c,pose,path))
    if candidates:
        _,c,p,path=min(candidates)
        if len(path)==1:r.reject[x,c,p]=r.reject.get((x,c,p),0)+1
        return path[0]
