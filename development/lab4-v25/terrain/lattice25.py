"""Reserve the plate route under visible congestion and only project productive transfers."""
from functools import lru_cache
from dynamics import encode
from work13 import area
from grain25 import Learner,COUNT
from listener25 import sequence,next_step
from clock25 import plan,CONFIG
from robust import journeys
from weather25 import predict
MODE=0

class Driver(Learner):
    def __init__(self):
        super().__init__()
        self.ready_time=0
        self.bowls=0
        self.clears=0
        self.detour=[]
        self.heat=0
        self.home=0
        self.task=None
        self.inactive=False
        self.last_good=False
        self.lag=0
        self.holds=0
        self.previous_style=0
    def watch(self,k,z,i):
        old=self.prev
        self.observe(k,z,i)
        self.ready_time=self.ready_time+1 if min(z[4])==0 else 0
        self.heat=self.heat+1 if min(z[4])<=20 else 0
        if old is not None:
            self.bowls+=int(old[2+i]==5 and z[2+i]==9)
            good=any(t>20 and u<t or t<=20 and u==23 for t,u in zip(old[4],z[4]))
            if good or old[3-i]!=z[3-i]:
                self.lag=0
            else:self.lag+=1
            if old[2+i]!=z[2+i]:self.detour.clear();self.task=None
            if z[2+i]==1 and old[2+i]!=1 and len(z[5])>len(old[5]):self.clears+=1
            elif good:self.clears=0

def direct(k,s,q,c,r):
    a=k.first[c][s]
    if r.detour:
        pose,target,move=r.detour[-1]
        if pose==s and target==c and k.moves[s][move]//4!=q//4:
            r.detour.pop()
            return move
        r.detour.clear()
    if a<4 and k.moves[s][a]//4==q//4:
        if r.clash<1 and r.still<3 and r.lag<14:return a
        choices=journeys(k,s,q//4).get(c,())
        if choices:
            route=min((moves for _,moves in choices),key=len)
            p=s
            for u in route[:8]:
                r.detour.append((p,c,u))
                p=k.moves[p][u]
            r.detour.reverse()
            return r.detour.pop()[2]
        return 4
    return a

def secure(k,z,i,r,h,mode):
    s,q,u,v,ts,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    if u==9:
        if r.last_hand>=10 or r.count>=2:return direct(k,s,q,k.goals[0],r)
        return
    if min(ts)>20:return
    full=max(ts)<=20
    blocked=v!=5 or r.peer_hand>=26
    if full and blocked or r.ready_time>=12 and (blocked or r.ready_time>=22) or r.clears>=2 or r.dry>=28:
        d,L=k.dist,k.link
        stock=dict(it)
        if u==1:
            choices=k.plates+tuple(c for c,w in it if w==5)
            if r.task not in choices:
                r.task=min(choices,key=lambda b:d[b][s]+min(L[b,p]for p,t in zip(k.pots,ts)if t<=20))
            return direct(k,s,q,r.task,r)
        if u==5:
            pots=tuple((p,t)for p,t in zip(k.pots,ts)if t<=20)
            if not any(p==r.task for p,t in pots):
                r.task=min(pots,key=lambda x:max(d[x[0]][s],x[1]+1)+.64*L[x[0],k.goals[0]])[0]
            return direct(k,s,q,r.task,r)
        if u==3:
            raw=tuple(c for c,t in zip(k.pots,ts)if t>20)
            choices=raw+tuple(c for c in k.counters if c not in stock)
            if r.task not in choices:
                if not choices:return
                r.task=min(choices,key=lambda c:d[c][s]+L[c,k.plates[0]]-(4 if c in raw else 0))
            return direct(k,s,q,r.task,r)

def attempt(k,z,i,r,h,mode):
    r.watch(k,z,i)
    if r.t<12:return
    if not r.accepted:
        if min(r.fail)<max(3,.119*r.t):return
        r.accepted=True
    elif min(r.fail)<.09*r.t:
        r.accepted=False
        r.plan.clear()
        return
    a=secure(k,z,i,r,h,mode)
    if a is not None:
        r.plan.clear()
        return a
    if r.count>=3 or r.clash>=2:
        r.plan.clear()
        r.avoid=4
        return
    if r.avoid>0:
        r.avoid-=1
        return
    if mode==4 and r.accuracy<.72 or mode==5 and r.accuracy<.66:return
    if mode in (6,8):style=r.style
    else:style=r.model
    if r.peer_hand>=27 or r.still>=9 and r.peer_hand>10:style=COUNT
    a=next_step(k,z,i,style,r)
    if a is not None:return a
    if r.episode_count>=110:return
    r.episode_count+=1
    typ=(11,10,12,13,11,11,11,14,12)[mode]
    limit=CONFIG[typ][0]
    moves=plan(k,z,i,style,min(limit+1,h),typ)
    if not moves:
        r.avoid=3
        return
    sequence(k,z,i,style,r,moves,19)
    return r.plan.pop()[1]

def choose(e,o,old):
    k=e.k;i=e.role
    if area(k)<0:return old(e,o)
    if not hasattr(e,'lattice25'):e.lattice25=Driver()
    r=e.lattice25
    a=attempt(k,encode(k,o),i,r,o['remaining'],MODE)
    return r.send(e,o,old,a)

