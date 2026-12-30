"""An option network trained to finish useful work within the remaining joint actions."""
from functools import lru_cache
from pathlib import Path
from forkact25 import choose
from sprout25 import load
from router27 import Course
from sunset29 import LateRoom,LateHall
from track25 import override
from dynamics import encode

CLOSE={}
@lru_cache(12)
def policy(tag):
    return load(Path(__file__).parent/('close29_'+tag+'.npz'))

class Closer(Course):
    def __init__(self,e,z,args):
        super().__init__(e,z)
        self.tag29,self.at29,self.shake29,self.kind29=args
        self.probe=(LateRoom if e.surface24==9 else LateHall)(e.k,z,e.role,e.surface24)
        self.skip29=False
        self.ending29=False

    def act27(self,e,o,old,params,version):
        if self.skip29:return super().act27(e,o,old,params,version)
        t=o['step'];w=self.w
        if (self.closed or self.stop) and not self.promoted and (not self.kind29 or self.model is None):
            self.skip29=True
            return super().act27(e,o,old,params,version)
        z=encode(e.k,o)
        if t:self.probe.note(z,w.last,t)
        if t>=self.at29 and not e.active and (self.promoted or self.kind29 and self.model is not None):
            if not self.ending29:
                self.ending29=True;self.probe.pick=-1
            u=choose(self.probe,z,t,policy(self.tag29),self.shake29)
            return w.sent(e,override(e,u),34)
        return super().act27(e,o,old,params,version)

