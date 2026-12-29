"""Restore access to an occupied station by continuing work at a different station."""
from functools import lru_cache
import crossing24 as base
from dynamics import encode
from work13 import area,enact
from robust import journeys
MODE=0

class Log(base.Log):
    def __init__(self):
        super().__init__()
        self.locked=None
        self.job=None
        self.total=self.rounds=self.dry=0
        self.deadline=self.signature=0
        self.last_wall=None
        self.greedy=0
        self.seen={}
        self.restore=[]
        self.delta=False
        self.breaks=0
        self.stage=0
        self.chance=0
    def see(self,k,z,i):
        o=self.prev
        super().see(k,z,i)
        if o is None:return
        j=1-i
        load=any(x>20 and y<x for x,y in zip(o[4],z[4]))
        clear=load or any(o[h]==5 and z[h]==9 or o[h]==9 and z[h]==1 for h in (2,3))
        moved=z[j]//4!=o[j]//4 or z[2+j]!=o[j+2]
        self.dry=0 if clear else self.dry+1
        if moved or clear:
            self.locked=None
            self.job=None
            self.total=0
            self.restore.clear()
            self.stage=0
            self.seen.clear()
        if self.locked is not None:self.total+=1
        key=z[i]//4,z[i+2]
        self.seen[key]=self.seen.get(key,0)+1

def missing(k,z,i):
    s,q,h,v,t,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
    free=journeys(k,s,q//4)
    food=[p for p,u in zip(k.pots,t)if u<=20]
    work=[p for p,u in zip(k.pots,t)if u>20]
    if h==9:
        return 9 if not any(c in free for c in k.goals) else None
    if h==3 and work:
        return 3 if not any(c in free for c in work) else None
    if h==5 and food:
        return 5 if not any(c in free for c in food) else None
    if h!=1:return None
    if any(w==9 and c in free for c,w in it)and any(c in free for c in k.goals):return None
    can_feed=any(c in free for c in k.onions+tuple(c for c,w in it if w==3))
    can_plate=any(c in free for c in k.plates+tuple(c for c,w in it if w==5))
    if can_feed and any(c in free for c in work):return None
    if can_plate and any(c in free for c in food):return None
    if work and not can_feed:return 1
    if food and not can_plate:return 2
    return 4

def trigger(k,z,i,l,h):
    if area(k)not in (1,2,3)or h<13:return False
    if l.locked is not None:return True
    mode=MODE%10
    delay=(13,8,20,26,10,16,12,22)[mode%8]
    if l.dry<delay or l.frozen<delay or l.their<delay:return False
    reason=missing(k,z,i)
    if reason is None:return False
    l.locked=reason
    l.last_wall=z[1-i]//4
    l.total=0
    l.restore.clear()
    l.stage=0
    l.breaks+=1
    return True

def expand(k,z,i,l):
    s,q,h,v,t,it=z[i],z[1-i],z[i+2],z[3-i],z[4],z[5]
    free=journeys(k,s,q//4)
    seen=l.seen
    x,y=s//4,q//4
    occupied=dict(it)
    family=MODE//10
    def choose(sites,item=0,prefer=False):
        opts=[]
        for c in sites:
            for f,m in free.get(c,()):
                if c in k.pots and h==5 and t[k.pots.index(c)]>0 and len(m)==1:continue
                end=f//4
                exposure=sum(seen.get((end,w),0)for w in (h,item))
                score=len(m)+.8*min(20,exposure)
                if prefer:
                    d=abs(end%k.w-y%k.w)+abs(end//k.w-y//k.w)
                    score+=.65*d
                opts.append((score,c,m))
        if opts:
            _,c,m=min(opts)
            return m
    # Try a productive alternate task whenever an essential fixture is occupied.
    if h==9:
        m=choose(k.goals)
        if m:return m
    if h==3:
        m=choose([p for p,u in zip(k.pots,t) if u>20])
        if m:return m
    if h==5:
        m=choose([p for p,u in zip(k.pots,t) if u<=20])
        if m:return m
    if h!=1 and (l.stage%3!=2 or family!=3):
        m=choose([c for c in k.counters if c not in occupied],1,True)
        if m:return m
    if h==1 and family!=1:
        if min(t)<=20 and any(p in free for p,u in zip(k.pots,t)if u<=20):
            m=choose(k.plates+tuple(c for c,w in it if w==5),5)
            if m:return m
        if max(t)>20 and any(p in free for p,u in zip(k.pots,t)if u>20):
            m=choose(k.onions+tuple(c for c,w in it if w==3),3)
            if m:return m
        if family in (0,2,3)and l.stage%4!=3:
            if l.locked in (1,3):candidates=k.plates
            elif l.locked in (2,5):candidates=k.onions
            else:candidates=k.onions+k.plates
            m=choose(candidates)
            if m:return m
    # Explore different waiting positions, reducing the chance of blocking a
    # viable exit. Repeat only after the same holding pattern has been observed.
    queue=[(s,())]
    reached={x,y};opts=[]
    for f,path in queue:
        cell=f//4
        if path:
            d=abs(cell%k.w-y%k.w)+abs(cell//k.w-y//k.w)
            prior=seen.get((cell,h),0)
            charge=len(path)*.37+.14*d+min(18,prior)*1.2
            opts.append((charge,path))
        for a,n in enumerate(k.moves[f][:4]):
            u=n//4
            if u in reached:continue
            reached.add(u)
            queue.append((n,path+(a,)))
    if opts:return min(opts)[1]
    return (4,)

def extra(k,z,i,l,h):
    if not trigger(k,z,i,l,h):return
    if not l.restore:
        plan=expand(k,z,i,l)
        l.restore=list(reversed(plan))
        l.stage+=1
    return l.restore.pop()

def response(k,z,i,h,l):
    prior=base.response(k,z,i,h,l)
    action=extra(k,z,i,l,h)
    l.delta=action is not None
    return action if l.delta else prior

def choose(e,obs,old):
    if area(e.k)not in(1,2,3):return old(e,obs)
    if not hasattr(e,'unlock24'):e.unlock24=Log()
    l=e.unlock24
    a=response(e.k,encode(e.k,obs),e.role,obs['remaining'],l)
    l.a=old(e,obs)if a is None else enact(e,a)
    return l.a

