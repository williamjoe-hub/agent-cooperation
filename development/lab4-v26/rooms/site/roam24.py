"""Traffic control for generated layouts. Only within-episode histories are used."""
from work13 import area,enact
from dynamics import encode
import rapid25,carriage25,bridgepg24,aisle25,express25,freight24,station24,road24,spare24

def choose(e,obs,prior,version=0):
    express25.enable(e)
    rapid25.enable(e)
    k=e.k;i=e.role
    where=area(k)

    if not hasattr(e,'driver24'):
        e.driver24=road24.Traffic()
        carriage25.enable(e)
        if not hasattr(e,'freight24'):e.freight24=freight24.History()
        if where==1:e.flow24=bridgepg24.Watch()
        e.station24=station24.History()
    w=e.driver24
    z=encode(k,obs);h=obs['remaining']
    if where==1:
        e.flow24.move=w.move
        e.flow24.watch(k,z,i)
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
        if where==1:
            flow=e.flow24
            active=(weak or flow.drive) and w.t>=14 and w.takes<1+w.t/8
            if active and not flow.coupon and w.idle<18 and w.still<10:
                if weak:flow.drive=17
                a=bridgepg24.run(e,z,flow,h,1)
            if a is None:flow.sequence=()
        if a is None and (weak or w.mode or w.slow>=9):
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
