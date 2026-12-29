"""Keep the previous driver for smooth order flow, intervening after sustained congestion."""
from work13 import area
from dynamics import encode
from concert26 import Member
from concerto26 import attempt
from freeze26 import escape
from usher26 import inner
from tempest26 import critical,opening,prior
from clock25 import plan
MODE=0

class Dispatch(Member):
    def __init__(self):
        super().__init__()
        self.danger=False
        self.backlog=0
        self.pending=0
        self.high=0
        self.silence=0
    def update(self,k,z,i):
        old=self.prev
        self.learn(k,z,i)
        if old is None:return
        ready=min(z[4])==0
        self.backlog=self.backlog+1 if ready else 0
        long=self.last_hand>=15 and self.peer_hand>=15
        hard=self.dry>=25 and (long or self.still>=10) or self.dry>=34
        if (hard or self.count>=6 and self.dry>=16 or
            self.clash>=4 and self.dry>=12 or self.still>=18 and self.dry>=16):
            self.danger=True
        self.silence+=1
        for j in (0,1):
            if old[2+j]==9 and z[2+j]==1 and z[5]==old[5]:
                self.silence=0
                self.high+=1

def choose(e,o,old,solver=plan):
    k=e.k;where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'anchor26'):e.anchor26=Dispatch()
    r=e.anchor26;i=e.role;z=encode(k,o);h=o['remaining']
    r.update(k,z,i)
    available=r.available()
    a=None;active=False
    if where==3:
        active=critical(k)
        if r.dry>=15 or r.clash>=2 or r.count>=4:
            a=inner(k,z,i,r,False)
            if a is not None:r.route.clear()
        if a is None and active and not available:
            a=opening(k,z,i,r,h,solver)
    if a is None and available:
        safety=r.danger
        if MODE in (1,3,4)and where==3:
            safety|=r.silence>=85 or r.backlog>=32
        if MODE in (2,3)and where==3:
            safety|=r.t>=42 and r.events*15<r.t or r.still>=20
        if safety or where==1:
            a=escape(k,z,i,r,h,0)
            if a is None and where!=0:a=attempt(k,z,i,r,h,0)
    return r.send(e,o,prior if active else old,a)

