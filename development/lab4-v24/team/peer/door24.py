"""Assign a single-entry stove by predicting occupation of its mouth."""
import lastcall24 as base
from culdesac24 import alleys
from work13 import enact
from dynamics import encode,step
from robust import journeys
from cross import predict
MODE=0

class Log:
    def __init__(self):
        self.prev=None
        self.a=4
        self.baseline=4
        self.n=self.since=self.immobile=self.stuck=self.ttl=self.free=0
        self.errors=[0,0,0]
        self.home=None
        self.deep=None
        self.pick=None
        self.visits={}
        self.cooldown=0
        self.recent=[]
        self.alley=None
        self.helped=False
        self.clash=False

    def see(self,k,z,i):
        o=self.prev
        self.prev=z
        self.n+=1
        self.cooldown=max(self.cooldown-1,0)
        self.recent.append(z)
        if len(self.recent)>8:self.recent.pop(0)
        if o is None:return
        j=1-i
        self.since=self.since+1 if z[j+2]==o[j+2] else 0
        self.immobile=self.immobile+1 if z[j]//4==o[j]//4 else 0
        wanted=k.moves[o[i]][self.a]//4
        self.stuck=self.stuck+1 if wanted!=z[i]//4 else 0
        self.clash=self.stuck>0 and wanted!=o[j]//4
        self.visits[(z[i]//4,z[j]//4)]=self.visits.get((z[i]//4,z[j]//4),0)+1
        if self.n<=75:
            for m in range(3):
                b=predict(k,o,j,m)
                w=step(k,o,*((b,self.a) if i else(self.a,b)))[0]
                self.errors[m]+=int((w[j],w[j+2])!=(z[j],z[j+2]))
        for chain,p,safe,d in alleys(k).values():
            if z[j]//4 in chain and z[j+2]==3:
                self.helped=True

def risk(k,z,i,l):
    s,q,h,v,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if h!=3 or v not in (1,3) or l.cooldown:return None
    site=alleys(k).get((s//4,k.moves[s][l.baseline]//4))
    if not site:return
    chain,p,safe,depth=site
    if depth<2:return
    if t[k.pots.index(p)]<=20:return
    crowded=q//4 in chain
    if not crowded:
        if l.n<8 or min(l.errors)<.17*min(l.n,75):return
        if l.immobile>7:return
    alt=t[k.pots.index(safe)]
    here=t[k.pots.index(p)]
    d=k.dist
    def arrival(r):
        u=r[1-i]
        if r[3-i]==3:
            return d[p][u]-d[p][s]
        if r[3-i]!=1:return 999
        return min(d[c][u]+k.link[c,p] for c in k.onions)-d[p][s]
    gap=arrival(z)
    moving=(len(l.recent)>2 and arrival(l.recent[-3])>=gap+1)
    gate=2*depth+2
    will_load=alt<=20 or d[p][q]<=d[safe][q]+1 or l.helped
    test=MODE%10
    if not crowded:
        if gap>gate+(1 if test==2 else 0):return
        if test in (0,2) and not will_load:return
        if test==1 and not moving:return
        if test==2 and not moving and v==1:return
        if test==3 and v!=3 and not l.helped:return
        if test==4 and not l.helped:return
        if test==5 and alt>20:return
        if test==6 and (not moving or not will_load):return
        if test==7 and (alt>20 or l.since>18):return
        if test==8 and (not l.helped and here<23):return
    l.alley=site
    l.ttl=42
    l.pick=None
    l.home=safe
    l.deep=p
    return True

def walk(k,z,i,l,sites):
    s,q,h,v,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    chain=l.alley[0]
    safe=l.home
    paths=journeys(k,s,chain[0])
    other=journeys(k,s,q//4)
    busy=q//4
    opts=[]
    for c,extra in sites:
        for f,m in paths.get(c,()):
            appears=0
            cur=s
            for a in m[:4]:
                cur=k.moves[cur][a]
                if cur//4==busy:
                    appears+=1
            n=len(m)
            value=n+(extra(f) if callable(extra)else extra)
            value+=3*appears - (c==l.pick)*1.5
            opts.append((value,c,m))
    if not opts:return
    _,c,m=min(opts)
    l.pick=c
    a=m[0]
    if a==5:
        if c==safe:
            if h==5 and t[k.pots.index(c)]>0:return 4
            l.ttl=0
            l.cooldown=5
        l.pick=None
        return a
    if l.clash and a==l.a:return 4
    if k.moves[s][a]//4!=busy:return a
    bypass=[]
    for f,n in other.get(c,()):
        cur=s
        for b in n:
            cur=k.moves[cur][b]
            if cur//4 in chain:break
        else:bypass.append(n)
    if bypass:
        path=min(bypass,key=len)
        if len(path)<len(m)+9 or l.stuck>=1:return path[0]
    if not l.stuck and v not in(3,9):return a
    potential={busy}
    cur=q
    goal=k.goals[0]if v==9 else l.deep
    for _ in range(6):
        b=k.first[goal][cur]
        if b>=4:break
        cur=k.moves[cur][b]
        potential.add(cur//4)
    sidestep=[]
    for u,f in enumerate(k.moves[s][:4]):
        dest=f//4
        if dest in chain or dest in (s//4,busy):continue
        degree=sum(y//4!=dest for y in k.moves[f][:4])
        penalty=l.visits.get((dest,busy),0)
        sidestep.append((5*(dest in potential)+.4*k.dist[c][f]+penalty-.8*degree,u))
    return min(sidestep)[1] if sidestep else a

def alt(k,z,i,l):
    s,q,h,v,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    c=l.home
    u=t[k.pots.index(c)]
    if h==3 and u>20 and not (u==21 and v==3 and k.dist[c][q]<k.dist[c][s]):
        return walk(k,z,i,l,[(c,0)])
    if h==3:
        points=[]
        for x in k.counters:
            if x in dict(it):continue
            def fee(f,x=x):
                # Store an ingredient close to the alternative stove while
                # leaving through a reachable approach to the next plate.
                return min(k.dist[o][f]+.4*k.link[o,c] for o in k.plates)+.2*k.link[x,c]
            points.append((x,fee))
        return walk(k,z,i,l,points)
    if u<=20 and h==1:
        points=[(x,lambda f:k.dist[c][f])for x in k.plates+tuple(x for x,w in it if w==5)]
        return walk(k,z,i,l,points)
    if u<=20 and h==5:
        return walk(k,z,i,l,[(c,0)])
    l.ttl=0
    l.cooldown=5

def response(k,z,i,h,l):
    if not alleys(k) or h<=45:return
    l.see(k,z,i)
    if l.ttl<=0 and not risk(k,z,i,l):return
    l.ttl-=1
    return alt(k,z,i,l)

def choose(e,obs,old):
    a=base.choose(e,obs,old)
    if not alleys(e.k) or obs["remaining"]<=45:return a
    if not hasattr(e,"door24"):e.door24=Log()
    l=e.door24
    l.baseline=a
    x=response(e.k,encode(e.k,obs),e.role,obs["remaining"],l)
    l.a=a if x is None else enact(e,x)
    e.crossing24.a=l.a
    return l.a

