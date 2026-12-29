"""Competing cooperative intent models, trained against multiple partner styles."""
from core import Controller
from robust import _view,COORDINATED,STATIC,WANDER
from dynamics import step

def observe_alt(self,z,original,mode):
    old=self.prev
    original(self,z)
    if old is None:
        self.team_profiles=[Controller(i,True,True,0) for i in range(6)]
        for item in self.team_profiles:item.k=self.k
        self.team_errors=[0.0]*6
        self.team_steps=0.
    else:
        self.team_steps=.985*self.team_steps+1
        j=1-self.i
        for num,b in enumerate(self.team_expected):
            u,_=step(self.k,old,*((b,self.last) if self.i else (self.last,b)))
            self.team_errors[num]=.985*self.team_errors[num]+int(u[j]!=z[j] or u[j+2]!=z[j+2])
        best=min(range(6),key=self.team_errors.__getitem__)
        rate=self.team_errors[best]/self.team_steps
        if self.team_steps>=10 and self.moves>.12*self.n and rate<min({'filtered':.125,'mix':.215,'align':.24,'early':.31}[mode], self.error+.014):
            self.mode=COORDINATED+best
            self.error=rate
            self.team_index=best
    view=_view(self.k,z,self.n-1)
    self.team_expected=[c.act(view,1-self.i) for c in self.team_profiles]

def propose(actor,z,remaining,mode):
    alt=actor.generic
    if mode=='align' and alt.mode>=COORDINATED and hasattr(alt,'team_index'):
        if not hasattr(alt,'aligned'):
            alt.aligned=[Controller(i,True,True,0) for i in range(6)]
            for c in alt.aligned:c.k=alt.k
        return alt.aligned[alt.team_index].act(_view(alt.k,z,400-remaining),actor.i)
    return None

