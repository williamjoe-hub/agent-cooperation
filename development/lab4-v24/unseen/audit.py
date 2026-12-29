from bench import *
import wave24 as m
from cross import predict
def audit(j,part=1):
    pack=read(trial(j,RULES[j%3],2,'team'))
    k=core.kitchen(initial(pack['m'],0));t0=time.perf_counter();n=0
    for ix,tr in enumerate(pack['traces']):
        for x in tr[::part]:
            for sty in range(3):
                m.audit(k,int(ix>=2),x[:6],sty)
                n+=len(m.expand(k,int(ix>=2),x[:6],sty,1))
    print(j,pack['m']['family'],n,round(time.perf_counter()-t0,3),m.expand.cache_info(),mem(),flush=True)
if __name__=='__main__':
    for j in range(*map(int,sys.argv[1].split(':'))):
        audit(j,int(sys.argv[2]))
        if mem()[-1]>280:purge()
