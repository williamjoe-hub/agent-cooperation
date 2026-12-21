"""Vary the turn at which the existing relay takes over."""
import cache9
base=cache9.choose
def apply(actor,z,r,original,mode):
    if actor.unseen or not cache9.applies(actor.k):return original
    high=min(actor.scores) >= 0.14*actor.acc and actor.acc>=9
    if mode=='trusted' and actor.generic.error>=.31:high=False
    if mode=='active':
        high=actor.acc>=11 and min(actor.scores)>=.165*actor.acc
    if mode=='confirm':
        if not hasattr(actor,'meter_prev'):
            actor.meter_prev=None;actor.meter_filled=0
        prev=actor.meter_prev
        actor.meter_prev=z
        if prev and z[3-actor.i]==3 and prev[3-actor.i]==1 and z[1-actor.i]//4%9==4:
            actor.meter_filled+=1
        high=high and actor.meter_filled>0
    return base(actor,z,r,original,not high)
def wrap(old,mode):
    def agent(self,z,r):
        cache9.choose=lambda actor,state,t,a,guard:apply(actor,state,t,a,mode)
        try:return old(self,z,r)
        finally:cache9.choose=base
    return agent
