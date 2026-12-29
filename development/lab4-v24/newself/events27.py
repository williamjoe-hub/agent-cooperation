from events26 import *
from events26 import Select as Main
from events25 import Clock as Old
import events26

class Fast(Main):
    def _jobs(self,a,b,v,w,s):
        if s:
            if s<0 and a==1:
                return ((-s//10-1,0,10+(-s)%10,0,0),)
            return ()
        out=super()._jobs(a,b,v,w,s)
        if b!=1:
            out=[e for e in out if not e[-1]]
        return out

events26.Select=Fast

if __name__=='__main__':
    import sys,gc
    cap,lag,offset,sh=map(int,sys.argv[1:5])
    scale=float(sys.argv[5])
    for m in sys.argv[6:]:
        test(int(m),cap,lag,offset,sh,False,scale=scale)
        gc.collect()

