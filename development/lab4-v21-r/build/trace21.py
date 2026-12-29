"""Compare all actions from accelerator and frozen controller using the same partner seeds."""
from lab21 import *
import hold21
def one(job):
    fast,idx,name=job
    if fast:sys.path.insert(0,str(D/'perf'))
    from submission import Agent
    import cross
    expected=D/'perf' if fast else R/'src'
    assert Path(cross.__file__).parent==expected
    f=Agent.act_batch
    trace=bytearray()
    def capture(self,obs):
        a=f(self,obs)
        trace.extend(a)
        return a
    Agent.act_batch=capture
    m=generate('multiroom',5718827) if idx==-1 else layouts()[idx]
    rec=hold21.one((m,name,1583713+15*41,2,'src'))
    assert len(trace)==1600
    return dict(data=rec,trace=trace.hex())
if __name__=='__main__':
    pairs=[(-1,'lagoon'),(1,'jasper'),(4,'balanced'),(7,'fjord'),(8,'apricot'),(9,'jasper'),(10,'apricot'),(12,'jasper'),(14,'patient'),(16,'fjord'),(19,'apricot')]
    with ProcessPoolExecutor(6,max_tasks_per_child=1) as pool:
        rows=list(pool.map(one,[(v,i,n)for i,n in pairs for v in (0,1)]))
    assert rows[::2]==rows[1::2]
    save(R/'logs/traces.json',dict(reference=freeze(R/'src'),patch=sha(D/'perf/cross.py'),pairs=rows[::2],actions=1600*len(pairs)))
    print('Identical',1600*len(pairs),flush=True)

