"""Compare in-process timing for the identical policy with different cache cleanup schedules."""
from lab24 import *
from allow24 import guard
import gc
from collections import Counter
def run(tag,m,name,n):
    guard(2200)
    src=R/'candidates'/tag/'src'
    sys.path.insert(0,str(src))
    from submission import Agent
    import lifetime25
    from core import kitchen
    from dynamics import initial,step,encode,decode
    spec=public()[m];k=kitchen(initial(spec,1))
    a=Agent(src)
    basic=Agent.act_batch
    expected=None
    for model in ('wrapped','plain','wrapped','plain'):
        method=a.act_batch if model=='wrapped' else a._each24
        seeds=[97424+l*7081 for l in range(n)]
        o=[initial(spec,x)for x in seeds]
        a.reset([x+1 for x in seeds],0)
        f=opponent(name,m,[x+2 for x in seeds],1)
        time0=time.perf_counter();core=time.process_time
        frames=[];wall=[];acts=[]
        gc.collect()
        log=Counter();t0=0
        def note(stage,d):
            nonlocal t0
            if stage=='start':t0=core()
            if stage=='stop':log[d['generation']]+=core()-t0
        gc.callbacks.append(note)
        for t in range(400):
            pt=core();wt=time.perf_counter();u=method(o)
            wall.append(time.perf_counter()-wt);frames.append(core()-pt)
            acts.append(u)
            v=f.act_batch(o)
            for j in range(n):
                z,r=step(k,encode(k,o[j]),u[j],v[j])
                o[j]=decode(k,z,t+1)
        gc.callbacks.remove(note)
        if expected:assert acts==expected
        expected=acts
        print(tag,m,name,model,round(sum(frames),2),round(sum(wall),2),round(max(wall),3),dict(log),flush=True)
if __name__=='__main__':
    for m,n in [(0,'balanced'),(4,'pg24_1'),(6,'patient')]:run('theta',m,n,8)

