"""Recognize non-scripted behavior and optimize the initial division of work."""
from pathlib import Path
from functools import lru_cache
from dynamics import encode
from forkact25 import choose
from rescue27 import send
from sprout25 import load
from track25 import Track
from arrange29 import Room,Hall
ROOT=Path(__file__).parent
STARTS={}
@lru_cache(12)
def model(key):return load(ROOT/('sunrise29_'+key+'.npz'))
def allow(w,t,v):
    n=min(w.bad);like=max(w.ll)
    if v==0:return False
    if v==1:return t>=6 and n>=max(2,.16*t)and w.other(5)
    if v==2:return t>=9 and n>=max(3,.19*t)and like<-.55*t-2.
    if v==3:return t>=11 and n>=max(3,.19*t)and like<-.6*t-3. and not w.strong(6)
    if v==4:return t>=5 and n>=1 and not w.strong(5)
    return False
def record(e,a):
    u=send(e,int(a))
    f=getattr(e,'forecast26',None)
    if hasattr(f,'probe'):f.probe.pick=-1
    for key in ('turns27','order29','player29','pantry27','coral27'):
        v=getattr(e,key,None)
        if hasattr(v,'w'):v.w.last=u
        elif hasattr(v,'last'):v.last=u
    return u
class Start:
    def __init__(self,e,z):
        self.w=Track();self.actor=(Room if e.surface24==9 else Hall)(e.k,z,e.role,e.surface24)
        self.started=False;self.done=False
    def action(self,e,o,old,settings):
        name,version,end=settings
        if self.done:return old(e,o)
        w=self.w;t=o['step'];i=e.role;m=e.surface24
        z=encode(e.k,o)
        if t:self.actor.note(z,w.last,t)
        w.observe(e.k,z,i,t)
        u=int(old(e,o))
        if t>=end:
            self.done=True;return u
        f=getattr(e,'forecast26',None)
        high=getattr(f,'promoted',False)
        if not self.started:
            if not e.active and (high or t<=20 and allow(w,t,version)):
                self.started=True;self.actor.pick=-1
            else:
                if t>=82:self.done=True
                w.last=u;return u
        if not high and ((t>=21 and w.strong(9))or t>=38 and not w.other(17)):
            self.done=True;return u
        a=choose(self.actor,z,t,model(name),int(m not in (1,7)))
        if u!=a:u=record(e,a)
        w.last=int(u)
        return u
def act(e,o,old):
    m=e.surface24
    if m not in STARTS:return old(e,o)
    if not hasattr(e,'sunrise29'):e.sunrise29=Start(e,encode(e.k,o))
    return e.sunrise29.action(e,o,old,STARTS[m])

