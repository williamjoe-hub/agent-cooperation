"""Deadline-aware tomato-free two-pot service with role estimation and occupied-lane routing."""
from math import inf
from functools import lru_cache
from work13 import area,enact
from dynamics import encode
from aisle24 import Log as Base,transit
from robust import journeys

MODE=0
class Log(Base):
    def __init__(self):
        super().__init__()
        self.go=False
        self.lastmate=None
        self.hands=self.supplied=self.plated=self.delivered=0
        self.turns=self.shelf=self.parked=0
        self.counts={}
        self.engage=0
    def see(self,k,z,i):
        o=self.prev
        super().see(k,z,i)
        if o is None:return
        j=1-i
        v,w=o[j+2],z[j+2]
        if v!=w:self.hands+=1
        if v==3 and w==1 and any(a>20 and a>b for a,b in zip(o[4],z[4])):self.supplied+=1
        if v==5 and w==9:self.plated+=1
        if v==9 and w==1:self.delivered+=1
        self.turns+=1
        if z[i+2]!=o[i+2]:self.choice=None
        if o[j]//4!=z[j]//4:self.parked=0
def close(k,z,i,r):
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    d=k.dist
    busy=q//4
    stock=dict(it)
    def dist(c,p):return d[c][p]
    need=[(p,t)for p,t in zip(k.pots,ts) if t>20]
    soup=[(p,t)for p,t in zip(k.pots,ts) if t<=20]
    # Prefer a complete trip through the selected interaction face.
    def faces(target):
        return journeys(k,s,-1).get(target,())
    def choose(rows):
        valid=[]
        for score,c,m in rows:
            if c==r.choice:score-=1.45
            if k.moves[s][m[0]]//4==busy:
                score+=min(3.5,.4*r.frozen+.2*r.clash)
            valid.append((score,c,m))
        if not valid:return
        _,c,m=min(valid)
        return c,m
    def drop(stations):
        opts=[]
        for c in k.counters:
            if c in stock:continue
            for f,m in faces(c):
                opts.append((len(m)+min(d[x][f]for x in stations),c,m))
        return choose(opts)
    if h==9:
        return choose((len(m),c,m)for c in k.goals for f,m in faces(c))
    if h==3:
        if not need:
            if v==5 and r.their<15 and min(ts)<9:
                p=k.pots[ts.index(min(ts))]
                if d[p][s]<=3 and d[p][q]>1:
                    return p,(4,)
                if d[p][s]>3:return p,(k.first[p][s],)
            return drop(k.plates)
        opts=[]
        for c,t in need:
            for f,m in faces(c):
                # Keep the faster pot productive, reserving an imminent last load.
                dupe=v==3 and t==21 and d[c][q]<=len(m) and len(need)>1
                nextleg=min(d[o][f]for o in k.onions)
                price=len(m)+3*(t-21)+.35*nextleg+6*dupe
                opts.append((price,c,m))
        return choose(opts)
    if h==5:
        if not soup:
            if v==3 and min(ts)==21 and r.their<13:
                p=k.pots[ts.index(21)]
                if d[p][s]<=3:return p,(4,)
                return p,(k.first[p][s],)
            return drop(k.onions)
        opts=[]
        for c,t in soup:
            for f,m in faces(c):
                penalty=v==5 and len(soup)==2 and d[c][q]<len(m) and t==min(ts)
                score=max(t+1,len(m))+min(d[g][f]for g in k.goals)+9*penalty+.08*len(m)
                opts.append((score,c,m))
        return choose(opts)
    delivered=[(len(m)+min(d[g][f]for g in k.goals),c,m)for c,vv in it if vv==9 for f,m in faces(c)]
    if delivered:return choose(delivered)
    onions=k.onions+tuple(c for c,w in it if w==3)
    plates=k.plates+tuple(c for c,w in it if w==5)
    load=[(len(m)+min(d[p][f]+.75*(t-21)for p,t in need),c,m)for c in onions for f,m in faces(c)] if need else []
    serve=[(len(m)+min(d[p][f]+.26*min(k.link[p,g]for g in k.goals)+.27*t for p,t in soup),c,m)for c in plates for f,m in faces(c)] if soup else []
    if not load:return choose(serve)
    if not serve:return choose(load)
    mode=MODE%10
    reserved=v==5 and r.their<max(18,min(ts)+9)
    if reserved:return choose(load)
    plate=min(serve)[0]
    onion=min(load)[0]
    # Determine the cost of serving after one more ingredient.
    t=min(ts)
    due=min(t-p for t,p in [(t,plate-.27*t)])
    # Reliability of a peer assigned to the less frequent plate job.
    passive=r.turns>32 and r.plated<.009*r.turns or r.their>=20
    dupe=not passive and v==1 and min(d[p][q]for p in plates)+1<min(d[p][s]for p in plates)
    slack=(5.,14.,1.,8.,5.,20.)[mode%6]
    threshold=slack+(.62 if mode in (0,1,4)else .2)*onion+(4 if passive else 0)
    wanted=due<=threshold
    if v==3 and not reserved and (min(u for p,u in need)<=22 or t<=14):wanted=True
    if dupe and mode!=1 and t>3 and max(ts)>21:wanted=False
    if r.choice in plates and not reserved:wanted=True
    return choose(serve if wanted else load)

def act(k,z,i,r):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if r.queue:
        x,a=r.queue.pop()
        if s//4==x and k.moves[s][a]//4!=q//4:return a
        r.queue.clear()
    got=close(k,z,i,r)
    if not got:return 4
    c,path=got
    r.choice=c
    a=path[0]
    if a==5:
        if c in k.pots and h==5 and ts[k.pots.index(c)]>0:return 4
        return a
    if a>=4:return a
    u=k.moves[s][a]//4
    if r.mutual and a==r.a:return 4
    if u==q//4:
        alt=k.detour(s,u,c)
        if alt>=0:
            extra=k.dist[c][k.moves[s][alt]]-k.dist[c][s]+1
            if extra<=3 or r.clash>=1 or r.frozen>=4:return alt
    if r.dry>=24:
        if r.dry%16 in (1,2,3,4,5):
            d=[]
            for b,t in enumerate(k.moves[s][:4]):
                if t//4 in (s//4,q//4):continue
                d.append((r.slots.get((t//4,q//4),0),b))
            if d:return min(d)[1]
    return transit(k,z,i,r,c,a)

def start(k,z,i,h,l):
    if l.n<10 or l.stable and l.flat<30:return False
    mode=MODE//10
    if mode==0:return True
    if mode==1:return l.dry>=23 or l.flat>=14 and l.hold>=7
    if mode==2:return l.dry>=39 or l.flat>=32 and l.their>=16
    if mode==3:return l.dry>=48 or l.flat>=38 and l.their>=20
    if mode==4:return l.n>=27 and l.their>=16 or l.dry>=19
    return False
def response(k,z,i,h,l):
    l.see(k,z,i)
    if not l.go:
        if not start(k,z,i,h,l):return
        l.go=True
    return act(k,z,i,l)
def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'tempo24'):e.tempo24=Log()
    l=e.tempo24
    b=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=old(e,obs)if b is None else enact(e,b)
    return l.a

