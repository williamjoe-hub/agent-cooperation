"""Enter a complementary role only on sustained evidence of an imitative partner."""
from dynamics import encode
from strait30 import Pilot
from helm30 import weights
class Team:
    def __init__(self,k,i,settings):
        self.actor=Pilot(k,i)
        self.mode=settings
        self.route=None
        self.last=4
    def select(self,e,z,k,i,t):
        key,mix,level,minimum=self.mode
        if t not in (15,21,29,38,52,67):return False
        c=getattr(e,'forecast26',None)
        if c is None or c.stop or c.promoted or c.closed:return False
        from router27 import bank,predict,vector
        m=e.surface24
        path=lambda tag:e.root24/('fit25_'+tag+'.npz')
        w=c.w
        prior=c.a.vote(k,z,i,t,m,bank(path('arrival10')))
        vec=vector(c.s,m,t,w,prior)
        p=predict(vec,bank(e.root24/'listen27.npz'))[1]
        prev=getattr(self,'previous',0.)
        self.previous=p
        if t<minimum or w.strong(6)or min(w.bad)<max(3,.12*t):return False
        code=getattr(e,'mode26',getattr(e,'mode25',-1))
        if code in (31,17):return False
        if p<level*.001:return False
        q=predict(vec,bank(path('switch')))[1]
        return (prev>.76 and q>.72)or(p>.985 and q>.92)
    def play(self,e,o,old):
        z=encode(e.k,o);t=int(o['step'])
        a=self.actor;a.last=self.last;a.observe(z,t)
        if not self.route:
            self.last=int(old(e,o))
            if e.active or not self.select(e,z,e.k,e.role,t):
                return self.last
            self.route=weights(self.mode[0])
            self.switch=t
        self.last=a.macro(self.route,self.mode[1])
        return self.last

def play(e,o,old,settings):
    if e.surface24 not in settings:return old(e,o)
    if not hasattr(e,'pilot30'):e.pilot30=Team(e.k,e.role,settings[e.surface24])
    return e.pilot30.play(e,o,old)

