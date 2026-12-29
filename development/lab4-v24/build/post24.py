"""Development comparison of two different passive-teammate recoveries."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unseen'/'release'))
from dynamics import encode
from work13 import enact,area
import united24,freight24,station24
import spare24,road24,larder24

def take(e,o,orig,last,mode):
    def prior(e,o):
        return last.choose(e,o,orig)
    if mode==0:return united24.choose(e,o,prior)
    if mode==1:return station24.choose(e,o,prior)
    if mode==2:return larder24.play(e,o,lambda e,o:united24.choose(e,o,prior),3)
    k=e.k
    if not hasattr(e,'traffic24'):e.traffic24=road24.Traffic()
    w=e.traffic24
    z=encode(k,o);spare24.pressure(k,z,e.role,w)
    if not hasattr(e,'bridgewatch24'):e.bridgewatch24=united24.History()
    p=e.bridgewatch24
    p.a=w.move
    a=united24.attempt(k,z,e.role,p,o['remaining'])
    zone=area(k);weak=(w.hits[0]+2*w.hits[2])*29<w.t
    active=zone in (0,1) or weak and w.held>=24 or w.still>=21
    if active and not (mode==4 and a is not None):
        q=spare24.decide(e,z,w,o['remaining'],0)
        if q is not None:a=q
    if a is None:
        w.seq=[];w.move=prior(e,o)
    else:
        e.uses24=getattr(e,'uses24',0)+1
        w.move=enact(e,a)
    return w.move

