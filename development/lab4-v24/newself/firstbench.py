from baseline import *
from inspect_routes import get
import team,swarmteam,exact,fast24
import hashlib,cProfile,pstats

def run(m,fast=False,profile=False):
    clean(); fast24.solve.cache_clear();fast24._opening.cache_clear()
    r,k,starts,_=get(m)
    opt=r['opt']
    orig=fast24.solve if fast else team.solve
    a=[0.0]*4
    count=[0]*4
    def span(slot,fn):
        def wrapped(*args,**kwargs):
            s=time.perf_counter()
            out=fn(*args,**kwargs)
            a[slot]+=time.perf_counter()-s;count[slot]+=1
            return out
        return wrapped
    prev=swarmteam.original,swarmteam.dynamic,exact.bonus,swarmteam.hand
    swarmteam.original,swarmteam.dynamic,exact.bonus,swarmteam.hand=[span(i,fn)for i,fn in enumerate((orig,)+prev[1:])]
    p=cProfile.Profile()
    if profile:p.enable()
    t=time.perf_counter();cpu=time.process_time()
    plans=[exact.solve(k,z,400,opt)for z in starts]
    elapsed=time.perf_counter()-t
    ct=time.process_time()-cpu
    if profile:
        p.disable()
        pstats.Stats(p).sort_stats('tottime').print_stats(24)
    swarmteam.original,swarmteam.dynamic,exact.bonus,swarmteam.hand=prev
    print('part',m,int(fast),round(elapsed,3),round(ct,3),*[round(x,4)for x in a],len(team._graph(k,opt)[1]),fast24._opening.cache_info().hits,mem(),flush=True)
    return plans,(elapsed,ct,*a)
def check(m,profile=False):
    left,time0=run(m,profile=profile)
    right,time1=run(m,True,profile)
    if left!=right:
        i=next(i for i,(a,b)in enumerate(zip(left,right))if a!=b)
        raise AssertionError((m,i,len(left[i]),len(right[i]),left[i][:12],right[i][:12]))
    print('same',m,len(left),round(time1[0]/time0[0],4),round(time1[1]/time0[1],4),round(time1[2]/time0[2],4),flush=True)
    return np.array([time0,time1])
if __name__=='__main__':
    targets=sys.argv[1:]
    cost=[]
    for m in targets:
        while avail()<1200:time.sleep(6)
        cost.append(check(int(m),len(targets)==1))
    print('all',np.sum(cost,axis=0).tolist())

