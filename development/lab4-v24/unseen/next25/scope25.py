if __name__=='__main__':
    import resource25
    resource25.wait()
"""Measure end-to-end CPU and GC, including the environment outside the decision timer."""
from pathlib import Path
import gc,json,sys,os,time
import expense25 as ex
import handover25,express25,rapid25,carriage25
import team,pair22,swarmteam,transfer8,exact,early24,cross,robust
from collections import Counter

def cache_rows():
    vals={}
    for mod in (team,pair22,swarmteam,transfer8,exact,early24,cross,robust,rapid25,express25,carriage25):
        for name,obj in list(vars(mod).items()):
            if getattr(obj,'__module__',None)!=mod.__name__ or not hasattr(obj,'cache_info'):continue
            c=obj.cache_info()
            if c.currsize:vals[mod.__name__+'.'+name]=tuple(c)
    return vals

def scope(j,peer,variant,mode,role=0):
    out=ex.D/f'scope-{mode}'
    out.mkdir(exist_ok=True)
    ex.D=out
    old_init=ex.submission.Episode.__init__
    old_act=ex.submission.Agent.act_batch
    times={}
    state={'tick':-1,'inside':0}
    stats=Counter()
    before=gc.get_threshold()
    gc_start=[]
    clear_at=[]
    def cb(phase,meta):
        if phase=='start':
            gc_start.append(time.perf_counter())
            return
        elapsed=time.perf_counter()-gc_start.pop()
        name=('in'if state['inside']else'out')+('post'if state['tick']>=20 else 'pre')+str(meta['generation'])
        stats[name]+=elapsed
        stats[name+'_calls']+=1
    def init(e,*args):
        old_init(e,*args)
        if mode&1:
            import lifetime25
            lifetime25.prepare(e)
    def act(agent,obs):
        t=state['tick']=obs[0]['step']
        state['inside']=1
        if mode&4 and gc.isenabled():
            gc.set_threshold(12000,20,20)
        try:
            res=old_act(agent,obs)
            if mode&2 and handover25.released(agent):clear_at.append(t)
            if t in (0,13,20,80,220,395):
                times[t]=dict(memory=ex.memory(),caches=cache_rows())
            return res
        finally:
            if mode&4:gc.set_threshold(*before)
            if not mode&24:state['inside']=0

    ex.submission.Episode.__init__=init
    if mode&24:
        import budget25,lifetime25
        def controlled(agent,obs):
            def core(agent,obs):
                return act(agent,obs)
            state['tick']=obs[0]['step']
            state['inside']=1
            try:
                if mode&16:
                    phase=getattr(agent.sessions[0],'release25',0)
                    actions=lifetime25.call(core,agent,obs)
                    if phase!=getattr(agent.sessions[0],'release25',0):clear_at.append(state['tick'])
                    return actions
                return budget25.call(core,agent,obs)
            finally:state['inside']=0
        ex.submission.Agent.act_batch=controlled
    else:ex.submission.Agent.act_batch=act
    a=time.perf_counter()
    b=time.process_time()
    gc.callbacks.append(cb)
    try:ex.sample(j,role,16,variant,peer,True)
    finally:gc.callbacks.remove(cb)
    whole_cpu=time.process_time()-b
    whole_wall=time.perf_counter()-a
    assert gc.get_threshold()==before
    details=dict(j=j,peer=peer,role=role,variant=variant,flags=mode,gc=dict(stats),frames=times,
        cleared=clear_at,whole_wall=whole_wall,whole_cpu=whole_cpu,threshold=before)
    (out/f'{j}-{role}-{peer}-{variant}.json').write_text(json.dumps(details,indent=1),encoding='utf8')
    print('whole',round(whole_wall,4),round(whole_cpu,4),'clear',clear_at,'threshold',before,flush=True)
    print('GC',[(k,round(v,3))for k,v in stats.most_common()if 'calls'not in k and v>.01])
    print('large',[(k,v[3])for k,v in times[20]['caches'].items() if v[3]>3000])
if __name__=='__main__':scope(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])if len(sys.argv)>5 else 0)



