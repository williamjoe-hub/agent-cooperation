"""Build an intervention dataset from frozen training teammates; no validation trajectories."""
from piertrain30 import *
from oartrain30 import locate,install
def spec(m):
    source=src30('dory')/('pilot29_lock5600.npz'if m==9 else'pace27_lilac5.npz')
    with np.load(source)as f:net=tr.joined(f[k]for k in 'AaBbCc')
    assert len(net)==(1216 if m==9 else 880)*80+80+80*48+48+49*(25 if m==9 else 19)
    return net,sha(source)
def setup(m,names,paths=None,dllfile='turnout'):
    dll=c.CDLL(str(P/f'{dllfile}{m}.dll'))
    I,U=c.c_int,c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),('train_residual30',[I]*4+[U]*8,I)]:
        f=getattr(dll,name);f.restype=ret;f.argtypes=args
    old=tr.file;tr.file=(lambda m,n:paths[n])if paths else locate
    init=tr.setup(dll,m,names)
    tr.file=old;install(dll,m)
    return dll,init
def dataset(cfg):
    budget(cfg.guard)
    names,slots=generate_sets(cfg)
    m=cfg.m;start=time.perf_counter()
    root=HOME/'teaching'/'turnout'/cfg.name;root.mkdir(parents=True,exist_ok=True)
    geo=layout(public()[m])[-1]
    teacher,ref=spec(m)
    dll,starts=setup(m,names)
    stamp=memo([P/f for f in ('turnout30.cpp',f'turnout{m}.dll','turnoutbase30.h','helm30.h','pier30.h','turnoutsample30.py')])
    source={n:sha(locate(m,n))for n in names}
    first=dict(config=vars(cfg),teacher=ref,source=source,stamp=stamp,map=public()[m]['map_hash'])
    n=cfg.n;assert n%2==0
    rec={};total=0
    for j in range(cfg.offset,cfg.batches,cfg.stride):
        f=root/f'pack{j}.npz'
        if f.is_file():
            assert read(f.with_suffix('.json'))['digest']==sha(f)
            continue
        budget(cfg.reserve)
        rng=np.random.default_rng(cfg.seed+j*4737)
        positions=starts[rng.integers(0,len(starts),n)]
        peers=slots[rng.integers(0,len(slots),n)]
        scales=rng.uniform(cfg.low,cfg.high,n).astype('f')
        draws=rng.random((n,400),dtype='f')
        x=np.empty((cfg.forks*n,1056),'i1');y=np.empty((len(x),32),'f')
        score=dll.train_residual30(cfg.seed+12971*j,n,cfg.forks,cfg.horizon,geo.ctypes.data,teacher.ctypes.data,
             positions.ctypes.data,peers.ctypes.data,draws.ctypes.data,scales.ctypes.data,x.ctypes.data,y.ctypes.data)
        assert score>=0 and np.isfinite(y).all(),score
        assert (np.arange(len(x))//cfg.forks==y[:,0]).all()
        assert np.all(y[np.arange(len(y)),8+y[:,2].astype(int)]==0.)
        alts=int(np.sum(y[:,8:14]>-6))-len(y)
        alt_time=np.minimum(cfg.horizon,400-y[:,1])
        env=int(n*400+((np.sum(y[:,8:14]>-6,axis=1)-1)*alt_time).sum())
        total+=env
        np.savez_compressed(f,x=x,y=y)
        seconds=round(time.perf_counter()-start,2)
        record=dict(**first,batch=j,digest=sha(f),trials=alts,steps=env,baseOrders=score/n,elapsed=seconds)
        save(f.with_suffix('.json'),record)
        print(cfg.name,j,len(x),env,'orders',round(score/n,4),'gain upper',round(float(np.max(y[:,8:14],axis=1).mean()),4),'seconds',seconds,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name')
    for k,v in dict(n=192,batches=32,forks=28,horizon=56,low=.86,high=1.19,pool='broad',offset=0,stride=1,seed=670192,guard=2440,reserve=1950).items():
        a.add_argument('--'+k,default=v,type=type(v))
    dataset(a.parse_args())
