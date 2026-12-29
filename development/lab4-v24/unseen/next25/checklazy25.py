"""Full equality and constructor memory smoke tests for optional lazy tables."""
from expense25 import *
import lazy25, play19

def same(x,y):
    assert type(x)==type(y),(type(x),type(y))
    if isinstance(x,np.ndarray):
        assert x.shape==y.shape and x.dtype==y.dtype
        assert x.tobytes()==y.tobytes()
    elif isinstance(x,dict):
        assert list(x)==list(y)
        for k in x:same(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for a,b in zip(x,y):same(a,b)
    else:assert x==y

def measure(mode):
    if mode=='audit':
        result={}
        for test,old,n in [(lazy25.service,service22.load,'service22.npz'),(lazy25.policy,play19.load,'actors19.npz')]:
            orig=old(src/n)
            new=test(src/n)
            assert list(orig)==list(new.labels)
            assert new.get(()) is None
            times=[]
            for key,value in orig.items():
                begin=time.perf_counter()
                candidate=new.get(key)
                times.append(time.perf_counter()-begin)
                same(value,candidate)
            result[n]=dict(entries=len(times),slowest_seconds=max(times),total_seconds=sum(times),equal=True)
        return result
    if mode=='lazy':
        service22.load=lazy25.service
        play19.load=lazy25.policy
    before=memory()
    t=time.perf_counter()
    actor=submission.Agent(src)
    total=time.perf_counter()-t
    after=memory()
    actor.reset([1],0)
    e=submission.Episode(actor,initial(generate('bottleneck',6183209),1))
    return dict(mode=mode,start=before,agent=after,seconds=round(total,4),unknown_memory=memory(),known22=e.config22 is not None)
if __name__=='__main__':print(json.dumps(measure(sys.argv[1])))
