"""Fast onion returns on a loop leave enough travel time to support the other cook."""
from functools import lru_cache
from dynamics import encode
from work13 import area
from weather25 import Log
from spring25 import forecast
from grain25 import Learner
from listener25 import attempt
from rivers25 import required
MODE=0

@lru_cache(64)
def harvest(k):
    if not k.ring:return False
    o,x=k.onions[0],k.goals[0]
    return k.link[o,x]>=min(k.link[o,p]+k.link[p,o]for p in k.pots)

def possible(k,z,i,w,h,mode):
    if w.t<18:return False
    if min(w.fail)<max(3,.12*w.t):return False
    if w.dry>37 or w.peer_hand>=38:return False
    if mode==1:return w.accuracy>.68
    if mode==2:return w.accuracy>.62 and (w.loads+2*w.goal)*36>=w.t
    if mode==3:return w.accuracy>.75
    return True

def choose(e,o,old):
    k=e.k;i=e.role
    if not required(k):return old(e,o)
    if not hasattr(e,'currant25'):e.currant25=Log()
    r=e.currant25
    z=encode(k,o)
    h=o['remaining']
    a=forecast(k,z,i,r,h,2,0)
    if harvest(k):
        if not hasattr(e,'helper25'):e.helper25=Learner()
        w=e.helper25
        if a is None and (MODE==0 or possible(k,z,i,w,h,MODE)):
            a=attempt(k,z,i,w,h,2)
        else:
            w.observe(k,z,i)
            w.plan.clear()
        w.last=r.send(e,o,old,a)
        return w.last
    return r.send(e,o,old,a)

