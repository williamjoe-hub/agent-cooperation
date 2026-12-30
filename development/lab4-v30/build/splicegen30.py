"""Collect two consecutive skill choices, sharing all exogenous draws within a comparison."""
from turnoutsample30 import *
from oartrain30 import allowed
import argparse
SHAPE=(1664,80)
def dataset(a):
    budget(a.guard)
    names,slots=generate_sets(a);m=a.m
    assert all(allowed(m,k)for k in names)
    root=HOME/'teaching'/'splice'/a.name;root.mkdir(exist_ok=True,parents=True)
    dll,init=setup(m,names,dllfile='splice')
    dll.sample_splice30.argtypes=[c.c_int]*4+[c.c_void_p]*10
    dll.sample_splice30.restype=c.c_int
    teacher,ref=spec(m)
    geo=layout(public()[m])[-1]
    code=memo([P/key for key in ('splicegen30.py','splice30.cpp',f'splice{m}.dll','turnout30.cpp','market30.cpp','turnoutbase30.h','turnoutsample30.py')])
    sources={k:sha(locate(m,k))for k in names}
    args={k:v for k,v in vars(a).items()if k not in ('batches','offset','stride','guard','reserve')}
    identity=dict(config=args,code=code,teacher=ref,geometry=public()[m]['map_hash'],peers=sources,slots=slots.tolist())
    start=time.perf_counter();n=a.n
    for j in range(a.offset,a.batches,a.stride):
        f=root/f'part{j}.npz'
        if f.is_file():
            v=read(f.with_suffix('.json'))
            assert v['cfg']==identity and v['digest']==sha(f)and v['index']==j
            continue
        budget(a.reserve)
        seed=a.seed+12707*j
        rng=np.random.default_rng(seed)
        pos=init[rng.integers(0,len(init),n)]
        idx=rng.choice(slots,n).astype('i')
        draws=rng.random((n,400),dtype='f')
        vals=rng.uniform(a.low,a.high,n).astype('f')
        vary=rng.choice(np.array([0,.025,.09,.19],'f'),n,p=[.5,.24,.19,.07])
        vals[::3]=1.
        x=np.empty((n*a.forks,SHAPE[0]),'i1');y=np.empty((len(x),SHAPE[1]),'f')
        steps=np.zeros(1,'i8')
        score=dll.sample_splice30(seed,n,a.forks,a.horizon,*[q.ctypes.data for q in (geo,teacher,pos,idx,draws,vals,vary,x,y,steps)])
        assert score>=0 and np.isfinite(y).all(),score
        assert np.array_equal(np.arange(len(y))//a.forks,y[:,0])
        assert np.all(y[:,8:16]>-5)and np.all(y[:,32]>-10)
        out=y[:,8:].reshape(-1,9,8)
        useful=out[:,:,0]>-10
        credit=np.where(useful,.48*out[:,:,0]+.52*out[:,:,1],-99.)
        early=credit[::1,::3].max(1)-credit[:,0]
        double=credit.max(1)-credit[:,0]
        gap=double-early
        delta=np.mean(gap)
        np.savez_compressed(f,x=x,y=y)
        t=round(time.perf_counter()-start,2)
        save(f.with_suffix('.json'),dict(cfg=identity,index=j,seed=seed,orders=y[::a.forks,3].astype(int).tolist(),base=score/n,steps=int(steps[0]),
             seconds=t,single=float(np.mean(early)),gain=float(np.mean(double)),digest=sha(f)))
        print(a.name,j,'orders',round(score/n,4),'steps',steps[0],'options',round(useful.sum(1).mean(),3),'single',round(early.mean(),4),
              'paired',round(double.mean(),4),'extra',round(delta,4),'size',round(f.stat().st_size/1e6,2),'time',t,flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('m',type=int);q.add_argument('name')
    for k,d in dict(n=128,forks=24,horizon=96,guard=3170,reserve=2200,seed=712039,pool='broad',low=.83,high=1.17,offset=0,stride=1,batches=90).items():
        q.add_argument('--'+k,type=type(d),default=d)
    dataset(q.parse_args())

