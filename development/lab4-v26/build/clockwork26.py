"""Multiroom service. Apply a long forecast only with a moving partner."""
from traffic26 import Forecast
from look26 import Foresee
from chamber26 import Room, WEIGHTS
from sprout25 import load

class Cook(Foresee,Forecast):
    def pick_task(self,z,t,p):
        self.extended=(len(p[0])==688)
        return super().pick_task(z,t,p)
    def features(self,z,t):
        if getattr(self,'extended',False):return super().features(z,t)
        return Forecast.features(self,z,t)

class Service(Room):
    def __init__(self,e,z,route,v):
        super().__init__(e,z)
        self.cook=Cook(e.k,z,e.role)
        self.route=route
        self.v=v
    def choose(self,e,z,t):
        key=super().choose(e,z,t)
        if self.v in (2,3,4,5) and key not in ('tonic','deli','abacus') and t>=24:
            w=self.log.log
            if min(w.bad)>max(3,.14*t):
                joint,slow,raw,imit,rule=self.predict(e,z,t)
                if joint>.32 and slow+raw<.24 and rule<.08:return 'abacus'
                if self.v in (3,4) and key=='basil' and slow+raw<.13 and rule<.06:return 'abacus'
        return key
    def select(self,e,name,t):
        super().select(e,name,t)
        if name=='abacus':
            self.strategy=load(self.route('station'))
        if name=='tonic' and self.v in (4,5):
            self.strategy=load(self.route('pantry'))

def control(e,o,prior,route,v):
    from dynamics import encode
    if not hasattr(e,'room26'):e.room26=Service(e,encode(e.k,o),route,v)
    return e.room26.play(e,o,prior)

