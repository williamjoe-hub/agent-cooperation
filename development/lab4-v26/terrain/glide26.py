"""Select early support for terminal aisles and separate slower partners from forecastable ones."""
from dynamics import encode
from work13 import area
from concert26 import Member
from concerto26 import attempt
from freeze26 import escape
from pressure26 import pressure,pockets
from wake26 import schedule,prior
MODE=0

class Watch(Member):
    def __init__(self):
        super().__init__()
        self.slow=0
        self.danger=0
        self.nonrule=0
        self.pulse=0
        self.neural=False
    def update(self,k,z,i):
        self.learn(k,z,i)
        if self.peer_hand>=18 and self.dry>=13 or self.count>=3 or self.clash>=3:
            self.danger=25
        else:self.danger=max(0,self.danger-1)
        if self.t<15:return
        miss=min(self.fail)/self.t
        low=self.events*13<self.t or self.excess>.56*self.ideal+3 or self.peer_hand>=20
        if low and miss>.25:
            self.slow=min(12,self.slow+1)
        else:self.slow=max(0,self.slow-1)
        if miss>.235 and (self.plate==0 or self.served*32<self.t)or self.slow>=5:
            self.nonrule=min(25,self.nonrule+1)
        else:self.nonrule=max(0,self.nonrule-1)

def support(k,z,i,r,horizon,mode,where):
    use=r.available()
    strong=not use
    if strong:return
    if mode==0:
        choose=where in (1,3) or where==2 and r.nonrule>=6
    elif mode==1:
        choose=where==1 or where==3 and (r.nonrule>=5 or r.danger) or where==2 and r.slow>=5
    elif mode==2:
        choose=where==1 or where==3 and (r.t<45 or min(r.fail)>.24*r.t or r.danger)
    elif mode==3:
        choose=where in (1,3)
    elif mode==4:
        choose=where==1 and r.t>32 or where in (2,3) and (r.danger or r.slow>=7)
    else:
        choose=where>0
    if not choose and not r.danger:r.queue.clear()
    if r.dry>=19 or r.still>=14 or getattr(r,'backup',None):
        a=escape(k,z,i,r,horizon,0)
        if a is not None:r.queue.clear();return a
    if where==3 and pockets(k)and (r.clash>=1 or r.dry>=10):
        a=pressure(k,z,i,r,1)
        if a is not None:r.queue.clear();return a
    if choose:
        return attempt(k,z,i,r,horizon,0)

def choose(e,o,old):
    k=e.k
    where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'glide26'):e.glide26=Watch()
    r=e.glide26;i=e.role;z=encode(k,o);h=o['remaining']
    r.update(k,z,i)
    if where==3 and pockets(k):
        a=schedule(k,z,i,r,h,1 if MODE in (0,1,3)else 0)
        if a is None:a=support(k,z,i,r,h,MODE,where)
        return r.send(e,o,prior,a)
    a=support(k,z,i,r,h,MODE,where)
    return r.send(e,o,old,a)

