"""Stay with the learned controller until both behaviour and topology justify a change."""
from work13 import area,Record,enact
from work_invite import run
from work_claim import keep
from work_last import close
from work_tunnel import divert
from work_rescue import swap
from work_self import upgrade,eligible,Prior,encode

def attempt(e,z,h):
    k,i=e.k,e.role
    zone=area(k)
    if zone<=0 and not k.bridge:return
    if zone>1 and e.response.unseen:return
    if not hasattr(e,'pilot'):e.pilot=Record()
    r=e.pilot
    r.see(k,z,i)
    if k.bridge:
        if r.error()>.14:return enact(e,close(r,k,z,i,h,112))
        return
    if h<=25 or r.n<13 or r.error()<.156:return
    weak=r.since>45 or r.hand>=22 or r.error()>.42 and r.events<.085*r.n
    if k.ring:
        if len(k.floor)==8:
            # A freely moving peer that plates regularly should keep its role.
            if (r.jobs[1] and r.hand<17 and r.static<6) or (r.n<32 and r.hand<12):
                return enact(e,run(r,k,z,i,h,71))
            return enact(e,keep(r,k,z,i,h,143))
        if z[i+2]==9 and r.carry>15 or getattr(r,'door',None):
            turn=run(r,k,z,i,h,71)
            if turn is not None:return enact(e,turn)
        if not e.response.unseen and len(k.floor)==16:
            if not weak and not r.stack:return
            mode=12
        else:mode=15
        return enact(e,swap(r,k,z,i,h,mode))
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
