"""Check planned paths on connected procedural kitchens once partner behavior is predictable."""
from dynamics import encode
from weather25 import Log
from spring25 import eligible
from clock25 import plan,CONFIG
from work13 import area
MODE=0
def choose(e,o,old):
    k=e.k;i=e.role
    if area(k)<0:return old(e,o)
    if not hasattr(e,'tower26'):e.tower26=Log()
    r=e.tower26;z=encode(k,o);r.see(k,z,i)
    m=MODE
    c=m%20
    if not eligible(r,4 if m<20 else 2)or r.count>=3:
        return r.send(e,o,old,None)
    if not r.route:
        h=min(o['remaining'],CONFIG[c][0]+1)
        seq=plan(k,z,i,r.style,h,c)
        if not seq:return r.send(e,o,old,None)
        r.commit(k,z,i,seq,52)
    return r.send(e,o,old,r.route.pop()[1])
