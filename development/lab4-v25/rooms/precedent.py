"""Reference ceiling for prior planners with an oracle class and a V24-R prefix."""
from hall import D,SRC,OLD
import tureen24,brigade24,sys
sys.path.append(str(OLD/'rooms'))
import turnover
class Planner:
    def __init__(self,mode):
        self.mode=mode
        self.legacy=tureen24.Guard()if mode<3 else turnover.Guard()
        self.old=brigade24.Run()
    def watch(self,k,z,i,last):
        self.old.watch(k,z,i,last)
        self.legacy.watch(k,z,i,last)
    def act(self,k,z,i,t):
        if self.mode==2:
            u=self.old.cycle(k,z,i,t)
            if u is not None:return u
        if self.mode<=2:return self.legacy.plan(k,z,i,t)
        return self.legacy.plan(k,z,i,t,self.mode)

