"""Traffic control for generated layouts. Only within-episode histories are used."""
from work13 import area,enact
from dynamics import encode
import aisle25,express25,freight24,station24,road24,spare24

def choose(e,obs,prior,version=0):
    express25.enable(e)
    k=e.k;i=e.role
    where=area(k)

    if not hasattr(e,'driver24'):
        e.driver24=road24.Traffic()
        e.freight24=freight24.History()
        e.station24=station24.History()
    w=e.driver24
    z=encode(k,obs);h=obs['remaining']
    if where in (1,3):
        if not hasattr(e,'aisle25'):e.aisle25=aisle25.History()
        e.aisle25.a=w.move
        action=aisle25.attempt(k,z,i,e.aisle25,h)
        if action is not None:
            spare24.pressure(k,z,i,w)
            w.seq=[]
            w.move=enact(e,action)
            return w.move
        if where==3:
            w.move=prior(e,obs)
            return w.move
    spare24.pressure(k,z,i,w)
    rule=w.t<8 or min(w.err)<=w.epoch*.112
    a=None
    if where==2 and not rule and version==0:
        w.move=prior(e,obs)
        return w.move
    if where in (0,1) and not rule:
        weak=(w.hits[0]+2*w.hits[2])*24<w.t or w.still>=10 or w.held>=27
        if weak or w.mode or w.slow>=9:
            a=spare24.decide(e,z,w,h,0)
    if a is None:
        w.seq=[]
        e.freight24.a=w.move
        e.station24.a=w.move
        a=freight24.attempt(k,z,i,e.freight24,h)
        if a is None:a=station24.attempt(k,z,i,e.station24,h)
    if a is None:w.move=prior(e,obs)
    else:
        e.uses24=getattr(e,'uses24',0)+1
        w.move=enact(e,a)
    return w.move

def take(e,o,orig,last,mode):
    return choose(e,o,lambda a,b:last.choose(a,b,orig),mode)
