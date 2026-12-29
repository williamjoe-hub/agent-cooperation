"""Inspect individual planner calls in a complete batch without changing their order."""
from record26 import *
import submission, copy
from collections import defaultdict
import joint11,branch15,replan14,transfer8,work_self,compose18,compose19,team,swarmteam,handoff8
import slope25,cadence24,packed25,early24,pair22,supply25
from functools import wraps
from time import process_time_ns
def instrument():
    times=defaultdict(int)
    def apply(module,name,label=None):
        old=getattr(module,name,None)
        if old is None:return
        key=label or module.__name__+'.'+name
        @wraps(old)
        def timed(*a,**kw):
            before=process_time_ns()
            try:return old(*a,**kw)
            finally:times[key]+=process_time_ns()-before
        if hasattr(old,'cache_clear'):timed.cache_clear=old.cache_clear
        setattr(module,name,timed)
    for obj,names in ((joint11,("graph","upgrade")),(branch15,("graph","upgrade")),(replan14,("graph","upgrade")),(transfer8,("graph","update")),(work_self,("graph","upgrade")),(compose18,("ensemble","upgrade")),(compose19,("ensemble","upgrade")),(pair22,("upgrade20","upgrade")),(early24,("_plan","branches")),
        (cadence24.Layout,('advance','connect','finish','bridge')),
        (cadence24.Motion,('__init__',)),
        (cadence24,('solve','improve')),
        (early24.Team,('pair',)),
        (packed25.Factory,('expand','prepare','solve','improve')),
        (slope25,('forecast',)),
        (supply25,('search',)),
    ):
        for name in names:apply(obj,name)
    return times
def trace(j,base,template,times,team,single):
    power()
    f,m,ss=scene(j);spec=generate(f,m)
    obs=[initial(spec,s)for s in ss]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0]);opt=choose(k.vector,base);zs=[encode(k,o)for o in obs]
    if single:
        ctrls=[team(opt)for s in ss]
    else:
        submission.Team=team
        agents=[]
        for i in range(2):
            agent=copy.copy(template);agent.reset([s+i+1 for s in ss],i);agents.append(agent)
    scores=[0]*16;timings=[]
    c0=time.process_time()
    for t in range(14):
        if t>0:obs=[decode(k,z,t)for z in zs]
        times.clear();c=time.process_time()
        if single:
            before=gc.get_threshold();gc.set_threshold(24000,10,10)
            pairs=[ctrl.pair(o)for ctrl,o in zip(ctrls,obs)]
            gc.set_threshold(*before)
        else:
            a,b=[agent.act_batch(obs)for agent in agents]
            pairs=list(zip(a,b))
        cpu=time.process_time()-c
        timings.append(cpu)
        if t<67 and cpu>.15:
            print(j,t,round(cpu,3),mem()[2],{key:round(q/1e9,3)for key,q in times.items()if q>=15000000},flush=True)
        for i,(x,y)in enumerate(pairs):
            zs[i],r=step(k,zs[i],x,y);scores[i]+=r
    print('final',j,f,sum(scores)/16,'scores',scores,'peak',round(max(timings),3),'total',round(sum(timings),3),'mem',mem(),flush=True)
if __name__=='__main__':
    args=sys.argv[1:]
    single='single'in args
    mod=args[0];team=importlib.import_module(mod).Team
    with np.load(BASE/'model.npz')as model:base=dict(model)
    template=None if single else submission.Agent(BASE)
    times=instrument()
    for j in args[1:]:
        if not j.isdigit():continue
        clear();trace(int(j),base,template,times,team,single)


