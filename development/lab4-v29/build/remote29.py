"""Consult a stochastic response to an observed nonscripted partner, current episode only."""
from pathlib import Path
from rail25 import fetch
from dynamics import encode
from track25 import Track
from rescue27 import send
from arrival25 import Arrival,bank
def table(key,m):
    return Path(__file__).parent/('turn29_%s_%d.npz'%(key,m))
class Reader:
    def __init__(self):
        self.w=Track();self.styles=Arrival();self.chosen=None
        self.probs=(.2,)*5
        self.recent=[]
        self.suspended=False
    def listen(self,k,z,i,t,e,m):
        self.w.observe(k,z,i,t)
        if self.chosen is not None:return
        self.styles.watch(k,z,i,t,self.w.last)
        if t in (12,17,23,32,43,60,80) and not e.active:
            self.probs=self.styles.vote(k,z,i,t,m,bank(e.root24/'fit25_arrival10.npz'))
            self.recent.append(tuple(map(float,self.probs)))
        if t>=80:self.chosen=True
    def allow(self,style,t,e):
        w=self.w
        if w.strong(6)or not w.other(9):return False
        r,b,p,g,c=map(float,self.probs)
        if style==0:return True
        if style==1:return r<.2 and p>.32 and g<.21
        if style==2:return min(w.bad)>=.155*t and r<.32 and g<.3 and b<.49
        if style==3:return r<.16 and p+c>.48 and b<.35 and g<.18
        if style==4:return hasattr(e,'forecast26')and e.forecast26.promoted and e.forecast26.use_reply
        if style==5:return hasattr(e,'forecast26')and e.forecast26.promoted
        if style==6:return r<.17 and p>.6
        if style==7:return r<.09 and g<.18
        if style==8:return w.dry<22 and r<.17 and min(w.bad)>.145*t
        if style==9:return g>.32 and r<.2
        if 10<=style<=15:
            if self.suspended:return False
            # Accept only with repeated evidence. A blocked pot without any progress
            # hands the decision back to the actor for the rest of this episode.
            if t>=14 and (w.dry>=27 or w.dry>=13 and min(w.old[4])>20 or w.still>=19 and t>24):
                self.suspended=True
                return False
            qs=self.recent
            if not qs:return False
            def yes(v):
                r,b,p,g,c=v
                return g<.045 and r<.10 and b<.14
            votes=sum(yes(x)for x in qs)
            if style==10:return (len(qs)>=2 and yes(qs[0]) and yes(qs[1]) and g<.18)
            if style==11:return votes>=2 and yes(qs[-1]) and votes>=len(qs)*.6 and w.moved>=.25*t
            if style==12:return g<.025 and r<.10 and b<.18 and w.moved>.25*t
            if style==13:return g<.14 and r<.1 and (p>.5 or c>.42) and votes>=1
            if style==14:return votes>=2 and yes(qs[-1]) and p>.56
            if style==15:return votes>=3 and votes>=.69*len(qs) and g<.15
        return False
def go(e,o,old,spec):
    key,delay,style,stop=spec
    k=e.k;i=e.role;t=o['step'];m=e.surface24
    if not hasattr(e,'player29'):e.player29=Reader()
    x=e.player29;w=x.w
    z=encode(k,o)
    x.listen(k,z,i,t,e,m)
    prev=w.last
    u=w.last=int(old(e,o))
    if e.active or t<delay or w.blocked>=3 or w.pause>=4 or (stop and t>=stop):return u
    if not x.allow(style,t,e):return u
    a=fetch(k,z,i,table(key.replace('@',str(i)),m),400-t)
    if a is None or u==a or a==prev and w.pause>=2 and a!=4:return u
    a=send(e,a)
    if hasattr(e,'track25'):e.track25.last=a
    if hasattr(e,'m25'):e.m25.last=a;e.m25.option=-1
    for key in ('order29','turns27','pantry27'):
        if hasattr(e,key):getattr(e,key).last=a
    return w.sent(e,a,33)
