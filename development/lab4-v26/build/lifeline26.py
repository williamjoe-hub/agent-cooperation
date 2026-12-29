"""A small episode-local fallback for a stationary teammate at a critical station."""
from option25 import paths
from track25 import override
from collections import Counter

def task(k,z,i,w,block):
    # Choose a reachable, immediately useful interaction assuming the blockage persists.
    s=z[i];h=z[2+i];g=z[3-i];p=paths(k,s,block)
    stock=dict(z[5])
    needy=[];warm=[];plates=[];onions=[];delivery=[];free=[]
    for c,st in zip(k.pots,z[4]):
        if c in p:
            if st>20:needy.append((p[c].d+3*(st-21),c))
            else:warm.append((max(p[c].d,st+1),c,st))
    for c in (*k.goals,*k.plates,*k.onions):
        if c not in p:continue
        d=p[c].d
        if c in k.goals:delivery.append((d,c))
        elif c in k.plates:plates.append((d,c))
        else:onions.append((d,c))
    full=[]
    for c in k.counters:
        if c not in p:continue
        d=p[c].d;v=stock.get(c,0)
        if v==0:free.append((d,c))
        if v==9:full.append((d,c))
        if v==5:plates.append((d,c))
        if v==3:onions.append((d,c))
    def first(v):return p[min(v)[1]].first if v else None
    if h==9:return first(delivery)
    if h==3:
        if needy:return first(needy)
        if warm and plates:return first(free)
        return None
    if h==5:
        if warm:
            u=first(warm)
            if u==5 and min(warm)[2]>0:return 4
            return u
        return first(free)if needy and onions else None
    if full and delivery:return first(full)
    if warm and plates and delivery and (not needy or min(warm)[0]<=min(plates)[0]+8 or not onions):
        return first(plates)
    if needy and onions:return first(onions)
    return None
class Unstick:
    def __init__(self):
        self.visits=Counter();self.actions=Counter()
        self.lock=None;self.next=None;self.priority=-1
    def try_help(self,k,z,i,w,level):
        # Every attempted position, facing and hand is kept inside a single episode.
        s,q,h,g=z[i],z[i^1],z[2+i],z[3-i];block=q//4;stock=dict(z[5])
        tag=(block,g)
        if self.lock!=tag:
            self.lock=tag;self.visits.clear();self.actions.clear()
            self.next=None
        def key(pos,hand,items):
            return pos,hand,items
        v=key(s,h,z[5]);self.visits[v]+=1
        if self.next is not None and self.next!=v:self.next=None
        # Try a different observable situation when waiting cannot open the path.
        cand=[]
        cell=s//4+(-k.w,k.w,1,-1)[s%4]
        d=k.moves[s]
        for a,p in enumerate(d):
            b=p//4
            hand=h;items=z[5];bonus=0.
            if a==4 or b==block:continue
            if a==5:
                if cell in k.counters:
                    value=stock.get(cell,0)
                    if (value>0)!=(h==1):continue
                    data=stock.copy()
                    if h==1:hand=data.pop(cell)
                    elif h!=9 and len(data)<(3 if level>1 else 2):data[cell]=hand;hand=1
                    else:continue
                    items=tuple(sorted(data.items()))
                    bonus=.5 if level==1 else 2.
                elif h==1 and (cell in k.onions or cell in k.plates):
                    hand=3 if cell in k.onions else 5;bonus=3.
                else:continue
            if (p,hand,items)==v:continue
            if a<4 and b==s//4:
                faced=b+(-k.w,k.w,1,-1)[a]
                if faced in k.onions or faced in k.plates:bonus=1.3 if h==1 else -.75
                elif faced in k.counters:bonus=1.15 if (h==1)==(faced in stock) else -.4
                elif faced in k.pots:bonus=-.4
            value=(p,hand,items)
            dist=abs(block%k.w-b%k.w)+abs(block//k.w-b//k.w)
            travel=self.visits[value]
            score=4.1*travel+2.3*self.actions[(v,a)]-bonus+.47*dist
            if a<4 and b!=s//4:score-=.47
            if a<4 and (h==1 and b+( -k.w,k.w,1,-1)[a] in k.plates):score-=.75
            cand.append((score,(a+w.step//7)%6,a,value))
        if not cand:return
        _,_,cmd,self.next=min(cand)
        self.actions[v,cmd]+=1
        return cmd
def assist(e,w,z,version):
    m=e.surface24
    if m not in (0,1,4,5,6,7):return
    i=e.role;k=e.k
    if e.active or w.strong(6):return
    urgent=(version%10==1)
    weak=(version%10>=3)
    since=min(w.still,w.nochange)
    if since<(6 if urgent else 9 if not weak else 14):return
    s,q,h,g=z[i],z[i^1],z[2+i],z[3-i]
    if g==5 and min(z[4])<=20 and min(z[4])>0:return
    if since<14 and w.dry<(8 if urgent else 13):return
    if w.dry<5 and since<19:return
    cmd=task(k,z,i,w,q//4)
    if cmd is not None:return cmd
    if w.dry<9 or version//10==1:return
    if not hasattr(e,'unstick26'):e.unstick26=Unstick()
    return e.unstick26.try_help(k,z,i,w,version//10)
def run(e,o,old,version):
    base=old(e,o)
    if e.active or e.surface24 not in (0,1,4,5,6,7):return base
    w=e.track25;z=w.old
    cmd=assist(e,w,z,version)
    if cmd is None:return base
    e.hits26=getattr(e,'hits26',0)+1
    if cmd==base:return base
    for f in ('sense24','m25'):
        if hasattr(e,f):getattr(e,f).last=cmd
    if hasattr(e,'score25'):e.score25.pick=-1
    return w.sent(e,override(e,cmd),9)
def trial(e,o,old,version,more):
    return run(e,o,old,version)
