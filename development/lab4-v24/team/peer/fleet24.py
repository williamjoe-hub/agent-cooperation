"""Value-guided station assignment plus short-horizon occupancy prediction."""
from functools import lru_cache
from peer24 import Log as Root,anticipate
from dynamics import encode
from work13 import area,enact
from robust import journeys
from collections import Counter
import errand24
MODE=0

class Log(Root):
    def __init__(self):
        super().__init__()
        self.go=False
        self.nxt={}
        self.board={}
        self.res=0
        self.task=None
        self.avoid=[]
        self.supply=0
        self.cold=0
        self.start=400
        self.count=0
        self.bounce=False
    def see(self,k,z,i):
        pre=self.last
        super().see(k,z,i)
        if pre is None:return
        j=1-i
        q,p=z[j],pre[j]
        if pre[j+2]==z[j+2]:
            moved=q//4
            if self.clash or moved==p//4 and k.moves[p][q%4]//4==pre[i]//4:
                moved=k.moves[p][q%4]//4
            self.nxt.setdefault((p//4,z[j+2]),Counter())[moved]+=1
        if z[i+2]!=pre[i+2] or z[4]!=pre[4]:
            self.task=None
        if z[4]!=pre[4]:
            self.board.clear()
        pair=z[i]//4,q//4
        self.count=self.board[pair]=self.board.get(pair,0)+1
        self.cold=self.cold+1 if min(z[4])>20 else 0
        self.bounce=bool(self.clash and k.moves[pre[i]][self.a]//4!=pre[j]//4)
        self.supply=self.supply+1 if z[i+2]==1 and pre[i+2]==3 and z[4]==pre[4] else 0

def target(k,z,i,l):
    j=1-i
    q,v,t=z[j],z[j+2],z[4]
    if v==9:return k.goals[0]
    r=anticipate(k,z,i,l)
    if r:return k.pots[r[1]]
    if v==1:
        if min(t)<6 and z[i+2]!=5:return k.plates[0]
        if max(t)>20:return k.onions[0]

@lru_cache(4096)
def avoid(k,s,y,c):
    opts=journeys(k,s,y).get(c)
    return min((len(m),m[0])for f,m in opts)if opts else (999,None)

def yield_to_job(k,s,q,to,i,h,v,l):
    if l.avoid:
        x,a=l.avoid.pop()
        if s//4==x and k.moves[s][a]//4!=q//4:return a
        l.avoid.clear()
    if to is None:return
    x,y=s//4,q//4
    if not (v==9 or v==5 and h!=9 or v==3 and h==1 and l.their<12):return
    cells=[y];t=q
    for r in range(8):
        if k.dist[to][t]==1:break
        t=k.moves[t][k.first[to][t]]
        if t//4!=cells[-1]:cells.append(t//4)
    if x not in cells[:4] or l.freeze>=6 or l.their>=17:return
    queue=[(s,[])]
    seen={x,y}
    for pose,path in queue:
        c=pose//4
        if c not in cells:
            l.avoid=list(reversed(path[1:]+[(c,4)]))
            return path[0][1]
        if len(path)>=3:continue
        for a,p in enumerate(k.moves[pose][:4]):
            if p//4 in seen:continue
            seen.add(p//4)
            queue.append((p,path+[(c,a)]))

def router(k,z,i,l,c,a):
    s,q,h,v=z[i],z[1-i],z[i+2],z[3-i]
    if a>=4:return a
    x,y=s//4,q//4
    moves=k.moves[s]
    dest=moves[a]//4
    if x==dest:return a
    if l.bounce and l.a==a:return 4
    if dest!=y and not l.clash and l.count<3:return a
    if MODE%10!=2:
        response=yield_to_job(k,s,q,target(k,z,i,l),i,h,v,l)
        if response is not None:return response
    if dest!=y and not l.clash:return a
    # A lane may be occupied by an actor looking at the wrong workstation.
    # If there is no bypass, try the side of the workstation least likely
    # to be used when the other cook leaves, rather than retreating far away.
    extra,alternative=avoid(k,s,y,c)
    if extra<=k.dist[c][s]+(3 if l.clash==0 and l.freeze<3 else 22):
        return alternative
    if l.clash<2 and l.count<4:return a
    stat=l.nxt.get((y,v),{})
    out=sum(stat.values())-stat.get(y,0)
    head=k.moves[q][q%4]//4
    candidates=[]
    for b,t in enumerate(moves[:4]):
        u=t//4
        if u in (x,y):continue
        if k.dist[c][t]>k.dist[c][s]+1:continue
        # Can we approach the blocked cell from an adjacent side?
        bypass=999
        for dd,p in enumerate(k.moves[t][:4]):
            if p//4 in (x,u,y):continue
            if y in (n//4 for n in k.moves[p][:4]):
                count=stat.get(p//4,0)
                bypass=min(bypass,(count+0.25)/(out+.75))
        prior=stat.get(x,0)+.25+(head==x)*1.2
        score=bypass-prior/(out+.75)+.1*l.board.get((u,y),0)
        if bypass<2: candidates.append((score,b))
    if candidates:
        loss,move=min(candidates)
        if loss<.05 or l.clash>=8:return move
    if (l.clash%7==4 or l.count%13==8) and l.their<16:
        opt=[(l.board.get((t//4,y),0),b)for b,t in enumerate(moves[:4]) if t//4 not in(x,y)]
        if opt:return min(opt)[1]
    return a

def plan(k,z,i,l,horizon):
    s,q,h,v,ts,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    if h==9:
        c=k.goals[0]
        return router(k,z,i,l,c,k.first[c][s])
    soft=anticipate(k,z,i,l) if MODE%10!=1 else None
    block=q//4 if l.freeze>=6 and l.their>=9 or l.clash>=3 else -1
    if block>=0 and (h==3 and max(ts)>20 or h==5 and min(ts)<=20):
        viable=[c for c,t in zip(k.pots,ts)if (h==3)==(t>20)]
        if not any(c in journeys(k,s,block)for c in viable):block=-1
    path=errand24.choose(k,block,s,h,ts,it,horizon,soft)
    if not path and block!=-1:path=errand24.choose(k,-1,s,h,ts,it,horizon,soft)
    if not path and soft:path=errand24.choose(k,-1,s,h,ts,it,horizon)
    if not path:
        c=k.onions[0]if max(ts)>20 else k.plates[0]
        return k.first[c][s] if h==1 else 4
    p=s
    for a in path:
        if a==5:break
        p=k.moves[p][a]
    c=p//4+(-k.w,k.w,1,-1)[p%4]
    if c in k.counters and h==3 and max(ts)>20:
        v0=[c for c,t in zip(k.pots,ts) if t>20]
        c=min(v0,key=lambda c:k.dist[c][s])
        return router(k,z,i,l,c,k.first[c][s])
    if h==1 and c in k.counters and l.flat>=9 and l.count>=3 and dict(it).get(c) in (3,5):
        c=k.onions[0] if max(ts)>20 else k.plates[0]
        return router(k,z,i,l,c,k.first[c][s])
    return router(k,z,i,l,c,path[0])

def trigger(k,z,i,l):
    err=l.error()
    if l.n<13 or err<.12 and l.flat<34:return False
    f=MODE//10
    if f==0:
        return l.flat>=21 and (l.mine>=11 or l.count>=4) or l.dry>=40 or l.waste>=28 and l.their>=20
    if f==1:
        return l.flat>=13 and (l.mine>=8 or l.count>=3) or l.dry>=31 or l.waste>=17 and l.their>=13
    if f==2:return l.dry>=44 or l.flat>=32 and l.their>=22
    if f==3:return True
    if f==4:return l.clash>=2 or l.flat>=10 or l.dry>=19 or l.waste>=15
    if f==5:return l.flat>=30 or l.dry>=62
    return False
def response(k,z,i,h,l):
    l.see(k,z,i)
    if not l.go:
        if h<11 or not trigger(k,z,i,l):return None
        l.go=True
        l.start=h
    return plan(k,z,i,l,h)

def choose(e,obs,old):
    if area(e.k)<0:return old(e,obs)
    if not hasattr(e,'fleet24'):e.fleet24=Log()
    l=e.fleet24
    b=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=old(e,obs)if b is None else enact(e,b)
    return l.a

