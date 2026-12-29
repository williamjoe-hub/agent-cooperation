"""Exhaustive start-pair regression, including the V22-S fallback and tie behavior."""
from bundle import *
import routes10,sync12,time
def loaded(path):
    return coord.load_library(path)
def orders(k,z,p):
    score=0;t=0
    for j,(a,b)in enumerate(p[:400],1):
        z,r=dynamics.step(k,z,a,b)
        score+=r
        if r:t=j
    return score,t
def verify(path,subset=(7,9)):
    new=loaded(path)
    baseline=loaded(R/'base'/'skills.npz')
    bonus=loaded(R/'base'/'extra10.npz')
    cyc=loaded(R/'base'/'cycle12.npz')
    for m in subset:
        then=time.time()
        g=tuple(map(tuple,dynamics.initial(M[m],0)['objects']))
        shortcuts=new[g];k=env(m)
        wins=collections.Counter();n=collections.Counter();oldtimes=collections.Counter();newtimes=collections.Counter()
        expect={7:15,9:13}[m]
        assert all(len(d)==expect for q,d,p in shortcuts)
        for s,u in itertools.permutations(sorted(k.floor),2):
            for a,b in itertools.product(range(4),repeat=2):
                z=(4*s+a,4*u+b,1,1,(23,23),())
                old=coord.connect(k,z,baseline[g])
                if g in bonus:old=routes10.improve(k,z,old,bonus[g])
                if g in cyc:old=sync12.improve(k,z,old,cyc[g])
                newer=routes10.improve(k,z,old,shortcuts)
                oc,ot=orders(k,z,old)
                nc,nt=orders(k,z,newer) if old!=newer else (oc,ot)
                if old!=newer:
                    assert nc>oc and nc==expect and nt<=400,(m,s,u,a,b,oc,nc,nt)
                    wins[s,u]+=1
                assert oc<expect or old==newer
                n[oc,nc]+=1
                oldtimes[ot]+=1;newtimes[nt]+=1
        print('map',m,'starts',sum(n.values()),'position pairs improved',len(wins),'scores',dict(n),'net orders',sum(wins.values()),'coverage',round(sum(wins.values())/sum(n.values()),6),'seconds',round(time.time()-then,3),flush=True)
        print('old final ticks',dict(sorted(oldtimes.items())),'new final ticks',dict(sorted(newtimes.items())),flush=True)
if __name__=='__main__':
    verify('shortcuts24.npz',tuple(map(int,sys.argv[1:]))or(7,9))
