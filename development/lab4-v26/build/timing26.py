"""Runtime-only audit. Does not expose board contents, behavior or any scores."""
from lab25 import *
from tournament25 import draw
def check(label,idx,tag='base',steps=52):
    guard(5900)
    root=B if tag=='base'else R/'src'if tag=='src' else R/'variants'/tag/'src'
    sys.path.insert(0,str(root))
    from arena.engine import Engine
    from dynamics import encode,decode,step
    from core import kitchen
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).parent==root
    from locked25 import fold
    f=fold(label);obs=Engine(f['maps'][idx]).reset(draw(f,idx)[0])
    row=draw(f,idx)[0]
    agents=[Agent(root)for _ in range(2)]
    for i,a in enumerate(agents):a.reset(row['seeds'+str(i)],i)
    k=kitchen(obs[0]);z=[encode(k,x)for x in obs];cs={}
    def instrument(obj,name,key):
        orig=getattr(obj,name)
        def record(*args,**kw):
            start=time.perf_counter()
            ans=orig(*args,**kw)
            cs[key]=cs.get(key,0.)+time.perf_counter()-start
            return ans
        setattr(obj,name,record)
    import cadence24,packed25,slope25
    for op in ['advance','connect','finish','bridge']:instrument(cadence24.Layout,op,'layout.'+op)
    for op in ['expand','prepare','solve','improve']:instrument(packed25.Factory,op,'factory.'+op)
    def run(j):
        cs.clear()
        start=time.process_time();now=time.perf_counter();got=agents[j].act_batch(obs)
        prof={'t':t,'role':j,'cpu':time.process_time()-start,'wall':time.perf_counter()-now,'phases':dict(cs)}
        return got,prof
    timeline=[]
    for t in range(steps):
        if available()<2650:guard(4150)
        a,pa=run(0);b,pb=run(1)
        timeline.extend([pa,pb])
        for r in (pa,pb):
            if r['cpu']>.78:print(label,t,r['role'],round(r['cpu'],3),{q:round(h,3)for q,h in r['phases'].items()if h>.1},flush=True)
        z=[step(k,state,u,v)[0]for state,u,v in zip(z,a,b)]
        obs=[decode(k,y,t+1)for y in z]
    save(R/'logs'/f'runtime-{tag}-{label}-{idx}.json',dict(steps=steps,tag=tag,timings=timeline))
    print('peak step / effort',max((round(x['cpu'],4),x['t']) for x in timeline),round(sum(x['cpu'] for x in timeline),3),flush=True)
if __name__=='__main__':check(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
