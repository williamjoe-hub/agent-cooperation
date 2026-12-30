"""An optional short opening, followed by a persistent role chosen from observed work."""
from pathlib import Path
from functools import lru_cache
from router27 import Course,model,POLICIES,bank,predict,vector
from dynamics import encode
from history29 import Room,Hall
from lens27 import Tower,Orbit
from forkact25 import choose
from rescue27 import send
from sprout25 import load
ROOT=Path(__file__).parent
SETTINGS={4: ('depot6800', 0, 0, 12, 1), 9: ('lock5600', 0, 0, 11, 1)}
@lru_cache(16)
def policy(m,tag):
    if tag=='anchor':return model(m)
    return load(ROOT/('pilot29_'+tag+'.npz'))

def vote(c,e,z,t,params):
    k=e.k;i=e.role;m=e.surface24
    prior=c.a.vote(k,z,i,t,m,bank(params('arrival10')))
    return predict(vector(c.s,m,t,c.w,prior),bank(e.root24/'listen27.npz'))

def ready(w,t,level):
    bad=min(w.bad)
    if level==0:return True
    if level==1:return bad>=1
    if level==2:return bad>=2
    if level==3:return bad>=max(2,.17*t)and not w.strong(7)
    if level==4:return bad>=1 and (not w.strong(5)or w.jams>=1)
    if level==5:return w.jams>=1 or w.dry>=18 or bad>=2
    if level==6:return t>=5 and bad>=1
    return False
def promote(m,s,w,t,form):
    r,b,p,g,c=map(float,s)
    if form==0:return False
    if form==1:return True
    if form==2:return t>=29
    if form==3:return t>=29 or c>.24
    if form==4:return c>.23 or p<.55
    if form==5:return t>=29 and p>.48
    if form==6:return c<.19 and g<.12
    if form==7:return c>.47
    if form==8:return t>=38 or c>.38
    if form==9:return t>=38
    if form==10:return p>.63
    if form==11:return g<.14
    if form==12:return p>.70
    if form==13:return g<.10 and c<.18
    if form==14:return p>.78 and g<.055
    return False

class Pioneer(Course):
    def __init__(self,e,z,config):
        super().__init__(e,z)
        self.config29=config
        tag,cut,until,form,reply=config
        self.pre=False
        self.keep=False
        self.done29=False
        self.alternate=None
        self.mode29=None
        self.first29=400
        self.reply29=False
        self.ready29=False
        self.m=e.surface24
        if tag=='anchor':ctor=Tower if self.m==9 else Orbit
        elif self.m in (4, 9):
            import onward29,pantry29
            ctor=onward29.Room if self.m==9 else pantry29.Pantry if self.m in pantry29.MODES else onward29.Hall
        else:ctor=Room if self.m==9 else Hall
        self.probe=ctor(e.k,z,e.role,self.m)
    def act27(self,e,o,old,params,version):
        if self.done29:return super().act27(e,o,old,params,version)
        t=o['step'];m=self.m
        w=self.w
        z=encode(e.k,o)
        if t:self.probe.note(z,w.last,t)
        tag,cut,until,form,reply=self.config29
        if not self.keep:
            a=super().act27(e,o,old,params,version)
            if self.promoted:
                s=vote(self,e,z,t,params)
                self.keep=promote(m,s,w,t,form)
                self.reply29=self.use_reply and reply
                if not self.keep:self.done29=True;return a
                if not self.pre:self.probe.pick=-1
            elif self.closed or t>=max(82,until)or self.stop:
                self.done29=True
                return a
            elif e.active or t>=until or not(ready(w,t,cut) if not self.pre else True):
                self.pre=False
                self.probe.pick=-1
                return a
            else:self.pre=True
        else:a=-1
        if self.first29==400:self.first29=t
        if self.alternate is None:self.alternate=policy(m,tag)
        u=None
        if self.keep and self.reply29:
            from adapter28 import suggest
            u=suggest(self.probe,z,t,m)
        if u is None:u=choose(self.probe,z,t,self.alternate,POLICIES[m][2])
        if u!=a:
            u=send(e,u)
            if hasattr(e,'aid27'):e.aid27.w.last=u
        return w.sent(e,u,31)

