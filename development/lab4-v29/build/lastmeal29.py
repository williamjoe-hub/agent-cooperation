"""Check if a reachable soup would miss its remaining delivery window after the proposed move."""
from functools import lru_cache
from dynamics import encode,step
from rescue27 import direct
from option25 import paths
from atrium25 import degree

@lru_cache(16000)
def reach(k,s,h,ts,loose,block):
    # Focus on a single order. Check all pots and loose items, including ready meals.
    return direct(k,s,h,ts,loose,block)

def forecast(k,z,i,block=-1):
    return reach(k,z[i],z[2+i],z[4],z[5],block)
def conflict(k,z,i,a):
    return k.moves[z[i]][a]//4==z[1-i]//4
def step_cost(k,z,i,a):
    # A static teammate is a conservative model for a close pass.
    q,r=step(k,z,*((4,a) if i else (a,4)))
    if r:return 1
    return 1+forecast(k,q,i)[0]

class Window:
    def __init__(self):
        self.own=0;self.idle=0
        self.prev=None;self.engaged=False
        self.since=-1;self.last=-1
        self.jams=0;self.advances=0;self.noevent=0
    def observe(self,z,i,t):
        if self.prev is not None:
            before=self.prev
            self.idle=(self.idle+1 if before[i^1]//4==z[i^1]//4 else 0)
            self.own=(self.own+1 if before[i]==z[i]and before[i+2]==z[i+2] else 0)
            self.noevent=self.noevent+1 if before[3-i]==z[3-i] else 0
        self.prev=z
    def safer(self,k,z,i,n,dt,u):
        if conflict(k,z,i,u):
            d,b=forecast(k,z,i,z[1-i]//4)
            if d<=n and d<=dt+2+self.own+self.idle:return d,b
        return dt,u
    def engage(self,k,z,i,t,a,mode):
        n=400-t
        if min(z[4])>20 and n<21 and z[i+2]!=9 and not any(w==9 for c,w in z[5]):return
        if n>(20,27,34,41,49,55,31,38,49,72)[mode%10]:return
        dt,u=forecast(k,z,i)
        if dt>n:return
        dt,u=self.safer(k,z,i,n,dt,u)
        if dt>n or u==a:return
        # Keep a productive partner's plate slot free, unless we already own the soup.
        h=z[i+2];v=z[3-i]
        if h!=9 and v==5 and min(z[4])<=20:
            d,_=forecast(k,z,1-i)
            # Do not impede someone who can finish the same meal.
            if d<=min(n,dt+2)and (self.idle<7 or min(z[4])>1):return
        if h!=9 and v==9 and n<=max(4,min(k.dist[c][z[1-i]]for c in k.goals)+2):return
        margin=mode//10
        delay=n-dt
        if margin==0:
            if step_cost(k,z,i,a)<=n:return
        elif margin==1:
            if delay>2 or step_cost(k,z,i,a)<=dt:return
        elif margin==2:
            if step_cost(k,z,i,a)<=dt+(1 if delay>=3 else 0):return
        elif margin==3:
            if delay>4 and self.idle<8 and self.own<2:return
            if step_cost(k,z,i,a)<=dt:return
        elif margin==4:
            if dt+3<=n and self.noevent<9 and self.own<=1:return
            if step_cost(k,z,i,a)<=dt:return
        elif margin==5:
            if dt+5<=n and n>22 and h!=9:return
        if n>=35 and h!=9 and all(r<=20 for r in z[4]):return
        self.engaged=True;self.since=t
        return u
    def finish(self,k,z,i,t):
        dt,u=forecast(k,z,i)
        if dt<999:
            dt,u=self.safer(k,z,i,400-t,dt,u)
            if u!=4 and self.own>=2 and conflict(k,z,i,u):
                d,b=forecast(k,z,i,z[1-i]//4)
                if d<999 and self.own>=4:return b
            return u
        return 4

def respond(e,o,old,mode):
    t=o['step'];k=e.k
    if t<315 or k.bridge or not k.pots or not k.goals or not k.onions or not k.plates:
        return old(e,o)
    if not hasattr(e,'window29'):e.window29=Window()
    w=e.window29;i=e.role
    z=encode(k,o)
    w.observe(z,i,t)
    if w.engaged:return w.finish(k,z,i,t)
    a=int(old(e,o))
    if e.active:return a
    u=w.engage(k,z,i,t,a,mode)
    if u is not None:return u
    return a

