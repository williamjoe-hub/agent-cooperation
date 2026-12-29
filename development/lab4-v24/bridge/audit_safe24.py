"""Direct Episode.act integration validation against the immutable V22-S archive."""
from probe24 import *
import stove24
groups.update(unseen=['cedar','runner','azure','mango','luna'])
def with_policy(module):
    def act(e,obs):
        if not hasattr(e,'sense24'):
            e.sense24=Style(SIGNAL);e.root24=D
        z=encode(e.k,obs)
        e.sense24.update(e.k,z,e.role)
        u=old(e,obs) if e.active or not module.eligible(e.k) else module.choose(e,obs,old)
        return e.sense24.sent(u)
    return act
def benchmark(group,n,a,tag='stove24'):
    import importlib
    controller=importlib.import_module(tag)
    layout={'stove24':'3','stove_safe24':'3','stove_quick24':'3','stove_route24':'3','stove_fast24':'3','circuit24':'2','ferry24':'8'}[tag]
    rows=[];times=[]
    for job in jobs(group,layout,n):
        Episode.act=old
        start=time.perf_counter()
        ref=cached(*job,a)
        elapsed=time.perf_counter()-start
        Episode.act=with_policy(controller)
        snap=Episode.act
        # The bench24.play helper installs an outer switch. Temporarily override
        # the original binding it sees to instrument active and inactive steps.
        import bench24
        bench24.old=snap
        try:
            start=time.perf_counter()
            result=play(*job,agent=a,save_trace=False,echo=False)
            wall=time.perf_counter()-start
        finally:
            bench24.old=old;Episode.act=old
        trial=[dict(peer=job[1],role=w['role'],idx=w['slot'],left=w['left'],old=v['score'],new=w['score']) for v,w in zip(ref['runs'],result['runs'])]
        rows.extend(trial)
        times.append((elapsed,wall))
        print('trial',job[1],round(elapsed,3),round(wall,3),summarize(trial),flush=True)
    print(group,summarize(rows),'wall',np.array(times).sum(0),flush=True)
    save(D/f"audit-{tag}-{group}.json",dict(archive=BASE,rows=rows,seconds=times))
if __name__=='__main__':
    a=newagent()
    for group in sys.argv[1].split(','):benchmark(group,int(sys.argv[2]),a,sys.argv[3]if len(sys.argv)>3 else 'stove24')
