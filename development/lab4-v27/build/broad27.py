"""Compare a longer forecast with the short policy on new families."""
import paths27 as paths
from dynamics import encode
from weather25 import Log
from spring25 import eligible
from work13 import area
def travel(e,o,old,version=0):
    k=e.k
    if not hasattr(e,'rivers27'):e.rivers27=Log()
    x=e.rivers27;i=e.role;z=encode(k,o)
    x.see(k,z,i)
    if not eligible(x,2)or x.count>=3:return x.send(e,o,old,None)
    if not x.route:
        seq=paths.plan(k,z,i,x.style,min(o['remaining'],paths.CONFIG[version][0]+1),version)
        if not seq:
            x.cool=5;x.active=False
            return x.send(e,o,old,None)
        x.commit(k,z,i,seq,48)
    return x.send(e,o,old,x.route.pop()[1])
def trial(e,o,old,etc):
    if e.active:return old(e,o)
    if e.surface24 is not None:
        return travel(e,o,old,int(etc[0]))
    import submission
    if not hasattr(submission,'wide_choice'):
        submission.own_prior26=lambda x,y:travel(x,y,type(x).prior25,int(etc[0]))
        submission.wide_choice=True
    return old(e,o)
