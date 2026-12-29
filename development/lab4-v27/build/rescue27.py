"""When one cook has stopped moving, try to finish work in the accessible component."""
from functools import lru_cache
from dynamics import encode
from option25 import paths
from clear27 import Turn
from work13 import enact
from track25 import Track
from atrium25 import degree

@lru_cache(8192)
def direct(k,start,hand,ts,items,obstacle):
    # Return a reachable next operation that minimizes the time to a plated order
    # while treating the other cook as stationary. No hypothetical through-moves.
    best=(999,4)
    r=paths(k,start,obstacle)
    if hand==9:
        for g in k.goals:
            if g in r:best=min(best,(r[g].d,r[g].first))
        return best
    stored=dict(items)
    if hand==1:
        for c,w in items:
            if w!=9 or c not in r:continue
            rr=paths(k,r[c].end,obstacle)
            for g in k.goals:
                if g in rr:best=min(best,(r[c].d+rr[g].d,r[c].first))
    for j,p in enumerate(k.pots):
        if p not in r:continue
        num=max(0,ts[j]-20)
        order=[3]*num+[5]
        target=order[0]
        if hand not in (1,target):
            drops=[(v.d,v.first,v.end) for c,v in r.items()if c in k.counters and c not in stored]
            states=[(dt,act,end,1,0)for dt,act,end in sorted(drops)[:4]]
        else:states=[(0,-1,start,hand,0)]
        for part,w in enumerate(order):
            nexts={}
            options=k.onions if w==3 else k.plates
            supply=[(c,0)for c in options]+[(c,1<<n)for n,(c,h)in enumerate(items)if h==w and c in r][:5]
            for elapsed,act,s,h,mask in states:
                if h==w:trips=[(elapsed,act,s,mask)]
                else:
                    routes=paths(k,s,obstacle)
                    trips=[]
                    for c,bit in supply:
                        if bit&mask or c not in routes:continue
                        u=routes[c]
                        trips.append((elapsed+u.d,act if act>=0 else u.first,u.end,mask|bit))
                for t,a,at,m in trips:
                    route=paths(k,at,obstacle)
                    if p not in route:continue
                    q=route[p]
                    cost=q.d
                    if w==5:
                        extra=elapsed+20 if num else ts[j]+1
                        cost=max(cost,extra-t)
                    duration=t+cost
                    if a<0:a=4 if q.first==5 and cost>q.d else q.first
                    key=q.end,m
                    val=(duration,a,q.end,1,m)
                    if key not in nexts or nexts[key]>val:nexts[key]=val
            states=sorted(nexts.values())[:6]
            if not states:break
        for t,a,u,_,_ in states:
            finish=paths(k,u,obstacle)
            for g in k.goals:
                if g in finish:best=min(best,(t+finish[g].d,a))
    return best

@lru_cache(4096)
def leave(k,s,block,n):
    # Find a passing square where the path to the next station is unobstructed.
    dist={block:0};todo=[block]
    for x in todo:
        for d in (-k.w,k.w,1,-1):
            v=x+d
            if v in k.floor and v not in dist:dist[v]=1+dist[x];todo.append(v)
    q=[(s//4,4,0)];seen={block,s//4};best=(-100.,4,0)
    for x,a,dt in q:
        if dt>0:
            value=1.5*min(dist[x],5)+1.6*degree(k,x)-.25*dt
            if n%3==1:value+=((x%k.w)-.5*k.w)*.57
            if n%3==2:value+=((x//k.w)-.5*k.w)*.65
            best=max(best,(value,a,x))
        if dt>=6:continue
        for b,d in enumerate((-k.w,k.w,1,-1)):
            v=x+d
            if v in seen or v not in k.floor:continue
            seen.add(v);q.append((v,b if dt==0 else a,dt+1))
    return best[1]

def prompt(k,z,i,n,span):
    s=z[i];q=z[1-i];h=z[2+i]
    r=paths(k,s,q//4);occupied=dict(z[5])
    if span<6:return leave(k,s,q//4,n%3)
    if span>=19:return 4
    if h==1:
        sites=k.plates if n%2==0 else k.onions
        alt=k.onions if n%2==0 else k.plates
        goals=[c for c in sites if c in r]
        if not goals:goals=[c for c in alt if c in r]
        if not goals:goals=[c for c,w in z[5]if c in r]
        if goals:return min((r[c].d,r[c].first)for c in goals)[1]
    elif h!=9:
        sites=[c for c in k.counters if c in r and c not in occupied]
        if sites and (span>12 or n%2):
            return min((r[c].d+.51*k.dist[c][q],r[c].first)for c in sites)[1]
    return leave(k,s,q//4,(n+1)%3)

def send(e,u):
    # Invalidate planned routes when the selected move is changed.
    a=Turn.send(None,e,u)
    if hasattr(e,'admission27'):e.admission27.w.last=a
    if hasattr(e,'forecast26'):
        f=e.forecast26;f.w.last=a
        for who in ('actor','new'):
            if hasattr(f,who):getattr(f,who).pick=-1
    if hasattr(e,'room26'):e.room26.last=a;e.room26.cook.pick=-1
    if hasattr(e,'score25'):e.score25.pick=-1
    if hasattr(e,'sense24'):e.sense24.last=a
    return a

class Aid:
    def __init__(self):
        self.w=Track();self.since=-1;self.count=0;self.obstacle=None
    def move(self,k,z,i,t,a,md):
        w=self.w
        y=z[1-i]//4
        h=z[3-i]
        if self.obstacle!=(y,h):
            self.since=-1;self.obstacle=y,h
        delay=(21,13,18,24,12,9)[md]
        if self.since<0 and w.still>=delay and w.nochange>=delay and w.dry>=delay+7:
            if h==5 and min(z[4])<=20 and w.still<29:return
            if w.strong(8) and w.still<33:return
            self.since=t;self.count+=1
        if self.since<0:return
        duration,u=direct(k,z[i],z[i+2],z[4],z[5],y)
        if duration<999:return u
        if md==0:return
        period=23 if md in(1,4,5)else 29
        lag=t-self.since
        n=lag//period+self.count
        if md==3:return leave(k,z[i],y,n%3) if lag%period<7 else None
        if md==2 and lag%period>19:return
        return prompt(k,z,i,n,lag%period)

def play(e,o,old,md):
    if e.k.bridge:return old(e,o)
    if not hasattr(e,'aid27'):e.aid27=Aid()
    aider=e.aid27;w=aider.w;t=o['step'];z=encode(e.k,o)
    w.observe(e.k,z,e.role,t)
    a=int(old(e,o))
    if not e.active and t>=13:
        u=aider.move(e.k,z,e.role,t,a,md)
        if u is not None and a!=u:a=send(e,u)
    w.last=a
    return a
def trial(e,o,old,etc):return play(e,o,old,int(etc[0]))

