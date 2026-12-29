"""Alternative thresholds for response to chronic queuing and plateauing service."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'release'))
from service_graph26 import attempt
from aisle_guard26 import escape,opening,critical,inner,pockets
from clock25 import plan
from connected26 import Watch,prior
from work13 import area
from dynamics import encode
from district25 import speed
MODE=0

class Reserve(Watch):
    def __init__(self):
        super().__init__()
        self.jammed=0
        self.emergency=0
        self.failed=0
        self.broke=0
        self.pauses=0
        self.deliveries=0
        self.recent={}
        self.latency=0
    def update(self,k,z,i):
        old=self.prev
        super().update(k,z,i)
        if old is None:return
        if self.last_meal==self.t:
            self.deliveries+=1
            self.failed=0
            self.emergency=0
            self.latency=0
            self.jammed=0
        self.pauses+=int(self.still>=3)
        self.jammed+=int(self.clash>=1 or self.still>=6 or self.count>=4)
        # Explicitly separate unproductive queues from normal cooking waits.
        dry=self.dry
        no_motion=self.still>=16 and self.peer_hand>=19
        frozen=dry>=25 and min(self.last_hand,self.peer_hand)>=14
        severe=dry>=33 or dry>=20 and self.count>=6 or no_motion and dry>=18
        stale=self.silent>=max(75,2.7*speed(k))and (self.jammed>=12 or self.backlog>=34)
        if severe or frozen or stale:
            self.emergency+=1
        if (self.dry>=25 and self.clash>=4)or self.dry>=40 or stale and self.backlog>=40:
            self.broke=max(self.broke,1)
        if self.emergency>=3 and not self.latency:
            self.latency=self.t

def launch(k,z,i,r,h):
    late=r.emergency>=2
    if MODE in (1,3):
        late|=r.backlog>=25 and r.dry>=17 or r.silent>=max(63,2.45*speed(k))and r.jammed>=8
    if MODE in (2,5):
        late=r.broke
    if MODE in (4,5):
        late|=r.emergency>=3 and r.peer_hand>=17
    if late:r.intervene=True
    if not r.intervene:return
    if MODE in (0,1,2,4,5) and not r.emergency and r.silent<3:
        r.intervene=False
        r.queue.clear()
        return
    a=escape(k,z,i,r,h)
    if a is not None:
        r.queue.clear()
        return a
    return attempt(k,z,i,r,h)

def choose(e,o,old,solver=plan):
    k=e.k;where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'broker26'):e.broker26=Reserve()
    r=e.broker26;i=e.role;z=encode(k,o);h=o['remaining']
    r.update(k,z,i)
    a=None;active=False
    if where==3:
        active=critical(k)
        if (r.dry>=23 or r.clash>=4 or r.count>=5) and (r.dry>=14 or r.still>=12):
            a=inner(k,z,i,r)
            if a is not None:r.route.clear()
        if a is None and active and (not r.available()or min(r.fail)<.10*r.t):
            a=opening(k,z,i,r,h,solver)
    if a is None and r.available():
        if where==1:
            a=escape(k,z,i,r,h,False)
            if a is None:a=attempt(k,z,i,r,h)
        elif where in (2,3)or MODE==5:
            a=launch(k,z,i,r,h)
    return r.send(e,o,prior if active else old,a)

