from market25 import *
import market25 as m
from freight24 import search
MODE=0
def choose(e,o,old):
    if area(e.k)<0:return old(e,o)
    if not hasattr(e,'shadow25'):e.shadow25=Log()
    r=e.shadow25
    h=o['remaining'];k=e.k;i=e.role;z=encode(e.k,o)
    r.see(k,z,i)
    if not r.accept(k,z,i,11) or r.count>=3:return r.send(e,o,old,None)
    if not r.route:
        var=(MODE%4,5,4,2)[MODE//4]
        seq=connect(k,z,i,r.style,h,var)if h>65 else ()
        if not seq:
            seq=search(k,i,z,r.style,min(97,h),False)
        if not seq:return r.send(e,o,old,None)
        r.commit(k,z,i,seq,32)
    return r.send(e,o,old,r.route.pop()[1])
