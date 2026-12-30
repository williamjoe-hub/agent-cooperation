"""Try to give the third onion to a cook already walking toward the dispenser."""
from functools import lru_cache
from dynamics import encode
from rescue27 import send

@lru_cache(16)
def geometry(k):
    if k.bridge or len(k.onions)!=1 or len(k.pots)!=2 or len(k.goals)!=1:return
    src=k.onions[0]
    pot=min(k.pots,key=lambda c:k.link[src,c])
    center=pot-1
    shelf=center-1
    far=shelf-k.w
    if shelf not in k.counters or far not in k.counters:return
    if not all(t in k.floor for t in (center,center-k.w,shelf-1,far-1,src+1)):return
    if k.link[src,pot]<10 or k.link[shelf,pot]>2:return
    return k.pots.index(pot),pot,center,shelf,far,src

class Offload:
    def __init__(self,layout):
        self.layout=layout
        self.old=None
        self.loads=self.sent=0
        self.plan=()
        self.hits=[]
        self.deadline=0
        self.still=0
        self.launch=0
    def play(self,k,z,i,t,mode):
        j,pot,center,shelf,far,src=self.layout
        s,b,h,g,timers,it=z[i],z[1-i],z[2+i],z[3-i],z[4],z[5]
        p=s//4;q=b//4;potstate=timers[j]
        prev=self.old
        self.old=(s,b,h,g)
        if prev is None:return
        a,d,r,l=prev
        if g==1 and l!=1:
            cell=d//4+(-k.w,k.w,1,-1)[d%4]
            if l==3 and cell==pot:self.loads+=1
            if l==9 and cell in k.goals:self.sent+=1
        if self.plan:
            self.still=self.still+1 if (a==s and h==r) else 0
            if (t-self.launch>5 and self.plan[0]==src and len(self.plan)>=8 and g!=3) or (self.still>4 and self.plan[0]!=pot) or t>self.deadline or timers[1-j]<23 or h not in (1,3):self.plan=()
            elif h!=r:self.plan=self.plan[1:]
        if (not self.plan and 38<t<321 and self.loads and self.sent and p==center and h==1 and r==3
            and q%k.w<shelf%k.w and q//k.w<=(3 if mode==1 else 4) and g in (1,3) and timers[1-j]==23 and potstate==21
            and it==((far,3),)):
            self.hits.append(t)
            self.launch=t
            self.still=0
            self.plan=(src,shelf,src,pot,shelf,pot,far,pot)
            self.deadline=t+61
        if not self.plan:return
        c=self.plan[0]
        if c in (shelf,far):
            if (c in dict(it)) != (h==1):
                self.plan=();return
        if c==pot and potstate<=20 and k.dist[pot][s]==1:
            return 4
        u=k.first[c][s]
        if c==src and h==1 and g==3 and p%k.w<=shelf%k.w and q%k.w<shelf%k.w:
            step=k.moves[s][u]//4
            if step==q or abs(step-q)==k.w or abs(step-q)==1:
                if q%k.w==p%k.w and k.moves[s][3]//4!=p:return 3
                if abs(step-q)==k.w and p%k.w<src%k.w+2:return 4
                if step==q:
                    aa=k.detour(s,q,c)
                    if aa>=0:return aa
        return u

def choose(e,o,old,mode=0):
    u=old(e,o)
    if e.active:return u
    if not hasattr(e,'offload30'):
        board=geometry(e.k)
        e.offload30=Offload(board) if board else None
    w=e.offload30
    if w is None:return u
    a=w.play(e.k,encode(e.k,o),e.role,o['step'],mode)
    if a is None or a==u:return u
    if hasattr(e,'forecast26') and hasattr(e.forecast26,'probe'):e.forecast26.probe.pick=-1
    return send(e,a)

def act(e,o,old):
    return choose(e,o,old)

def install(submission,args):
    old=submission.Episode.act
    mode=int(args[0]) if args else 0
    submission.Episode.act=lambda e,o:choose(e,o,old,mode)
