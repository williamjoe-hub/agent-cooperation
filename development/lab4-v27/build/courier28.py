"""Condition supply and food preparation on actual exchanges, with no identity across games."""
from bridgegate27 import Divider
from arrival25 import bank
from dynamics import encode
import pantry27
PAN={1:(10,2),2:(17,2),8:(12,2)}
class Exchange(Divider):
    def willing(self,e,z,t,v):
        if t not in (25,39,52):return False
        w=self.w;bad=min(w.bad)
        if w.strong(7)or bad<max(2,.095*t)or bad>.36*t:return False
        chef=w.stats[1 if self.a.side else 0]
        if chef[2]<(.148*t if t<=25 else .12*t) or w.moved<.04*t:return False
        r,b,p,_,_=self.guess.vote(e.k,z,e.role,t,e.surface24,bank(e.root24/'fit25_arrival10.npz'))
        if r>.24 or b>.46 or p<=.55:return False
        if v==1 and self.a.side and t>25:return False
        if v==2 and self.a.side:return False
        return True
    def act(self,e,o,old,config,version):
        from bridgegate27 import choose,model,override
        if self.stop:return old(e,o)
        w=self.w;t=o['step'];z=encode(e.k,o)
        if t:self.a.note(z,w.last,t)
        if self.policy is None:
            w.observe(e.k,z,e.role,t);self.guess.watch(e.k,z,e.role,t,w.last)
            if t in (25,39,52) and not e.active and self.willing(e,z,t,version):
                name,at,self.twist=config
                self.policy=model(name,at)
            elif t>=52:self.stop=True
        if self.policy is not None:
            move=choose(self.a,z,t,self.policy,self.twist)
            return w.sent(e,override(e,move),18)
        w.last=int(old(e,o));return w.last
def choice(e,o,old,delay,variant):
    if hasattr(e,'crossing27')and e.crossing27.policy is not None:return old(e,o)
    result=pantry27.play(e,o,old,delay,variant)
    if hasattr(e,'crossing27'):e.crossing27.w.last=int(result)
    return result
def combined(e,o,old,delay,variant,ver):
    def prior(q,a):
        if not hasattr(q,'crossing27'):q.crossing27=Exchange(q,encode(q.k,a))
        return q.crossing27.act(q,a,old,('pebble',2880,0),ver)
    if not delay:return prior(e,o)
    return choice(e,o,prior,delay,variant)
def trial(e,o,old,etc):
    delay,v,ver=map(int,etc)
    if e.surface24==2:return combined(e,o,old,delay,v,ver)
    return choice(e,o,old,delay,v)

