"""Maintain the incumbent in productive runs and intervene only after visible service problems."""
from functools import lru_cache
from dynamics import encode
from work13 import area
from concert26 import Member
from concerto26 import attempt
from recovery26 import escape
from freeze26 import escape as old_escape
from pressure26 import pockets
from usher26 import inner
from tempest26 import critical,prior,opening
from clock25 import plan
from district25 import speed
MODE=0

class Watch(Member):
    def __init__(self):
        super().__init__()
        self.silent=0
        self.intervene=False
        self.episode=0
        self.delivered=0
        self.progress=0
        self.last_meal=0
        self.backlog=0
        self.risk=0
        self.suspect=False
    def update(self,k,z,i):
        old=self.prev
        self.learn(k,z,i)
        if old is None:return
        for who in (0,1):
            if old[who+2]==9 and z[who+2]==1:
                s=old[who]
                if s//4+(-k.w,k.w,1,-1)[s%4]in k.goals:
                    self.delivered+=1
                    self.last_meal=self.t
        self.silent=self.t-self.last_meal
        self.backlog=self.backlog+1 if min(z[4])==0 else 0
        jam=self.last_hand>=10 and self.peer_hand>=10 and (self.dry>=15 or self.count>=3 or self.clash>=3)
        covered=self.still>=14 and self.peer_hand>=17
        self.risk=self.risk+1 if jam or covered else max(0,self.risk-1)

def antidote(k,z,i,r,h,mode):
    mild=mode in (1,3)
    early=mode in (2,3)
    if r.risk>=2 or r.dry>=22 or r.backlog>=27 and r.dry>=10:
        r.intervene=True
    if early and (r.backlog>=22 or r.clash>=3 or r.peer_hand>=23 and r.still>=6):
        r.intervene=True
    if mode!=4 and r.t>=62 and r.silent>=max(56,speed(k)*2.2):
        r.intervene=True
    if not r.intervene:return
    if mild and r.silent<=7 and r.dry<8:
        r.intervene=False
        r.queue.clear()
        return
    a=escape(k,z,i,r,h,1)
    if a is not None:
        r.queue.clear()
        return a
    return attempt(k,z,i,r,h,0)

def choose(e,o,old,solver=plan):
    k=e.k;where=area(k)
    if where<0:return old(e,o)
    if not hasattr(e,'buoy26'):e.buoy26=Watch()
    r=e.buoy26;i=e.role;z=encode(k,o);h=o['remaining']
    r.update(k,z,i)
    a=None;active=False
    if where==3:
        active=critical(k)
        if r.dry>=11 or r.clash>=2 or r.count>=3:
            a=inner(k,z,i,r,False)
            if a is not None:r.route.clear()
        if a is None and active and (not r.available()or min(r.fail)<.10*r.t):
            a=opening(k,z,i,r,h,solver)
    if a is None and r.available():
        if where==1:
            a=old_escape(k,z,i,r,h,0)
            if a is None:a=attempt(k,z,i,r,h,0)
        elif where==0:
            if r.dry>=25 or getattr(r,'backup',None):a=escape(k,z,i,r,h,1)
        elif where in (2,3):a=antidote(k,z,i,r,h,MODE)
    return r.send(e,o,prior if active else old,a)

