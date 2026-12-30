"""Public kitchens. React to changes of role and speed inside the current game."""
from dynamics import encode
from strait30 import Pilot
from helm30 import weights
class Team:
    def __init__(self,k,i,settings):
        self.actor=Pilot(k,i)
        self.mode=settings
        self.route=None
        self.last=4
        self.watcher=None
        self.blocked=0
    def select(self,e,z,k,i,t):
        # The regular controller independently decides when the collaborative
        # opening diverges and when a particular response is justified.
        code=getattr(e,'mode26',getattr(e,'mode25',-1))
        key,mix,kind,minimum=self.mode
        if t<minimum:return False
        if kind==0:return code in (17,31)
        if kind==1:return code in (17,31,5)
        if kind==2:return code in (17,31) and self.actor.count[1][6]==0
        w=self.watcher
        if w.strong(7) or min(w.bad)<max(3,.125*t):return False
        if kind==3:return code not in (17,31)
        if kind==4:return True
        if kind==5:return code not in (17,31) and (w.stats[1][9]>=1 or w.moved>t*.56)
        return False
    def play(self,e,o,old):
        z=encode(e.k,o);t=int(o['step'])
        a=self.actor;a.last=self.last;a.observe(z,t)
        if not self.route:
            if self.mode[2]>=3:
                if self.watcher is None:
                    from track25 import Track
                    self.watcher=Track()
                self.watcher.last=self.last
                self.watcher.observe(e.k,z,e.role,t)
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

