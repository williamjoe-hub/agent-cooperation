"""Stay with the learned controller until both behaviour and topology justify a change."""
from work13 import area,Record,enact
from work_invite import run
from work_tunnel import divert
from work_rescue import swap
from work_self import upgrade,eligible,Prior,encode

def attempt(e,z,h):
    k,i=e.k,e.role
    zone=area(k)
    if zone<=0:return
    if not hasattr(e,'pilot'):e.pilot=Record()
    r=e.pilot
    r.see(k,z,i)
    if h<=25 or r.n<13 or r.error()<.156:return
    weak=r.since>45 or r.hand>=22 or r.error()>.42 and r.events<.085*r.n
    if k.ring:
        if len(k.floor)==8:
            return enact(e,run(r,k,z,i,h,71))
        if z[i+2]==9 and r.carry>15 or getattr(r,'door',None):
            turn=run(r,k,z,i,h,71)
            if turn is not None:return enact(e,turn)
        if not e.response.unseen and len(k.floor)==16:
            if not weak and not r.stack:return
            mode=12
        else:mode=15
        return enact(e,swap(r,k,z,i,h,mode))
    if e.response.unseen:
        return enact(e,swap(r,k,z,i,h,12))
    if zone==2:
        return enact(e,divert(r,k,z,i,h,41))
    if weak or r.stack or r.dry>=19:
        return enact(e,swap(r,k,z,i,h,14))

class Team(Prior):
    def pair(self,obs):
        t=obs['step']
        if t==13 and self.k is not None and self.start==0 and t<len(self.actions) and eligible(self.k):
            tail=upgrade(self.k,encode(self.k,obs),400-t,self.option,self.actions[t:],1)
            self.actions=self.actions[:t]+tail
        return super().pair(obs)
