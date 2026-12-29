"""Make a committed detour if a service loop is blocked by an indecisive cook."""
from work13 import area,enact
from dynamics import encode
from robust import journeys
import united24,express25
MODE=0

def tasks(k,s,h,v,ts,it,age):
    loads=tuple(p for p,t in zip(k.pots,ts)if t>20)
    served=tuple((p,t)for p,t in zip(k.pots,ts)if t<=20)
    if h==9:return tuple((c,0,0)for c in k.goals)
    jobs=[]
    if h==3 and loads:
        for c in loads:
            jobs.append((c,2*(ts[k.pots.index(c)]-21),0))
    elif h==5 and served:
        for c,t in served:
            jobs.append((c,min(k.link[c,g]for g in k.goals)*.45,t))
    elif h==1:
        for c,w in it:
            if w==9:jobs.append((c,-40,0))
        if served:
            for c in k.plates+tuple(c for c,w in it if w==5):
                penalty=9 if v==5 and len(served)==1 and age<25 else -5
                jobs.append((c,penalty+.5*min(k.link[c,p]for p,t in served),0))
        if loads:
            for c in k.onions+tuple(c for c,w in it if w==3):
                jobs.append((c,.5*min(k.link[c,p]for p in loads),0))
    else:
        for c in k.counters:
            if c not in dict(it):jobs.append((c,0,0))
    return jobs

class History:
    def __init__(self):
        self.z=None
        self.n=self.same=self.their=self.dry=self.err=self.ours=0
        self.a=4
        self.visits={}
        self.path=[]
        self.cooldown=self.attempts=0
        self.timer=self.busy=0
    def observe(self,k,z,i):
        old=self.z
        self.z=z
        if old is None:return
        self.n+=1
        self.cooldown=max(0,self.cooldown-1)
        j=1-i
        peer=old[2+j]==z[2+j]
        own=old[2+i]==z[2+i]
        self.ours=self.ours+1 if own else 0
        self.their=self.their+1 if peer else 0
        self.same=self.same+1 if old[j]//4==z[j]//4 else 0
        prod=any(t>20 and v<t or v>20 and t<=20 for t,v in zip(old[4],z[4])) or (9 in old[2:4] and 1 in z[2:4] and old[5]==z[5] and not(9 in z[2:4]))
        self.dry=0 if prod else self.dry+1
        if prod or not own:
            self.err=self.attempts=0
            self.visits.clear()
        if not own or not peer:
            self.path.clear()
        if k.moves[old[i]][self.a]//4!=z[i]//4:self.err+=1
        c=z[i]//4
        self.visits[c]=self.visits.get(c,0)+1
    def next(self,k,x,y):
        if self.path:
            p,a=self.path.pop()
            if x==p and (a>=4 or k.moves[x*4][a]//4!=y):return a
            self.path.clear()
    def add(self,k,s,path):
        self.path=[]
        for a in path:
            self.path.append((s//4,a));s=k.moves[s][a]
        self.path.reverse()
        self.attempts+=1
        self.cooldown=4+len(path)//2

def travel(k,s,h,v,ts,it,y,age):
    paths=journeys(k,s,y)
    jobs=tasks(k,s,h,v,ts,it,age)
    choices=[]
    for c,penalty,wait in jobs:
        for pose,p in paths.get(c,()):
            if wait>=len(p):
                p=p[:-1]+(4,)*(wait+1-len(p))+(5,)
            choices.append((len(p)+penalty,len(p),c,p))
    if choices:return min(choices)[-1]
    return None

def around(k,s,ban,n):
    out=[]
    for _ in range(n):
        nxt=[(u,a)for a,u in enumerate(k.moves[s][:4])if u//4 not in (s//4,ban)]
        if not nxt:break
        ban=s//4
        s,a=min(nxt)
        out.append(a)
    return tuple(out)

def attempt(k,z,i,r,left):
    if not k.ring or area(k)!=1:return
    r.observe(k,z,i)
    s,q,h,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    x,y=s//4,q//4
    first=r.next(k,x,y)
    if first is not None:return first
    if r.cooldown or left<5:return
    d=(27,20,16,21,31,18,25,23)[MODE]
    if r.dry<d or r.ours<d*.61 or r.their<d*.69 or r.err<3:return
    if max(r.visits.values(),default=0)<5:return
    alt=travel(k,s,h,v,ts,it,y,r.their)
    if alt:
        if MODE in (2,3,5) and len(alt)>10:
            alt=alt[:(len(alt)+1)//2]
    elif MODE in (0,1,3,4,5,6):
        alt=around(k,s,y,len(k.floor)-2)
    if not alt:return
    r.add(k,s,alt)
    r.err=0
    return r.next(k,x,y)

def choose(e,obs,old):
    express25.enable(e)
    if not hasattr(e,'detour25'):e.detour25=History()
    r=e.detour25
    a=attempt(e.k,encode(e.k,obs),e.role,r,obs['remaining'])
    if a is None:r.a=united24.choose(e,obs,old)
    else:
        e.used24=getattr(e,'used24',0)+1
        r.a=enact(e,a)
    return r.a

