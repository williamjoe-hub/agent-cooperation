"""Generate paired action values with random-but-matched policy draws, training peers only."""
from coach26 import *
import coach26
T=R/'rooms'
OUT=D/'shadow'
def model(m,peer):
    if peer.startswith('pg_'):
        ro=H if peer.startswith('pg_aurora')else L
        return ro/'rooms/stockroom'/peer[3:]/'rl9.npz'
    if peer.startswith('mate'):
        a,t=peer[4:].split('-')
        return T/'partners'/f'peer_9_{a}/net{t}.npz'
    return file(m,peer)
def groups(m,kind):
    if m==9:
        source=T/'studies/dev/base'
        names=[p.stem[2:]for p in sorted(source.glob('9-*.npz'))]
        warm=[s for s in names if s.startswith(('mate','live'))]
        pg=[s for s in names if s.startswith(('pg_','pg24_'))]
        if kind=='tonic':return source,pg
        if kind=='abacus':return source,warm
        if kind=='basil':return source,warm+pg
    source=R/'studies/probe/base'
    actors=[f'pg24_{j}'for j in [11,13,15,16,17,19,31,32,33,34]]
    known=['live0-128','live1-160','live2-128','live3-96','live0-32','live1-64','live64-96','scratch-1-96','wide-3-200','supply-1-168','serve-1-168']
    if kind.startswith('pg'):want=actors
    elif kind.startswith('warm'):want=known
    else:want=actors+known
    return source,[s for s in want if (source/f'{m}-{s}.npz').exists()]
def params(m,kind):
    name=kind.split('_')[-1]
    if m==9:
        return T/'release/agent'/f'{kind}26.npz'
    g=name.rstrip('0123456789');p=ACT/g/f'net{name[len(g):]}.npz'
    return p if p.exists()else B/f'fit25_{name}.npz'
def execute(a):
    guard(a.guard)
    m=a.m;tic=time.perf_counter();rng=np.random.default_rng(a.seed)
    obj='shadowroom26' if m==9 else'shadowcanto26'
    dll=lib(obj)
    dll.paired26.argtypes=[I,I,U,U,U,U,I,I,I,U,U,U,U];dll.paired26.restype=I
    source,pop=groups(m,a.tag)
    assert all(model(m,n).exists()for n in pop)
    print(a.tag,len(pop),flush=True)
    coach26.file=model;setup(dll,m,pop)
    p=params(m,a.tag)
    nx=448 if m==9 else 336
    with np.load(p,allow_pickle=False)as f:
        v=[f[k]for k in 'AaBbCc']
        if len(v[0])<nx:v[0]=np.pad(v[0],((0,nx-len(v[0])),(0,0)))
        assert v[0].shape==(nx,80)and len(v[-1])==19
        weights=joined(v)
    hist=np.ascontiguousarray([np.load(source/f'{m}-{n}.npz')['tr']for n in pop],'int16')
    assert hist.shape==(len(pop),2,8,400,24),hist.shape
    out=OUT/(a.tag+a.suffix);out.mkdir(parents=True,exist_ok=True)
    signature=dict(config=vars(a),peer={n:sha(model(m,n))for n in pop},names=pop,baseline=sha(p),source=sha(ACT/'shadow26.h'),script=sha(__file__),dims=nx)
    if (out/'spec.json').exists():assert read(out/'spec.json')==signature
    else:save(out/'spec.json',signature)
    num=a.n;size=num*a.positions
    buf=[np.empty(x,dt)for x,dt in [((size,nx),'f'),((size,18),'f'),((size,3,18),'f'),((size,8),'i')]]
    for j in range(a.chunks):
        filename=out/f'part{j:03d}.npz'
        q=rng.integers(len(pop),size=num);i=rng.integers(2,size=num)
        start=rng.choice([16,20,24,30,38,48,60,76,96,130,165,205,255,305],size=num)
        if j%3==0:start=rng.choice([16,20,24,30,38,48,60],size=num)
        if j%7==3:start=rng.integers(245,347,size=num)
        pre=q*16+i*8+rng.integers(8,size=num)
        ids=np.ascontiguousarray(np.column_stack([i,q,start,pre,np.zeros(num),np.full(num,a.positions)]),'i')
        temp=rng.uniform(a.low,a.high,size=num).astype('f')
        temp[rng.random(num)<.38]=1.
        seed=int(rng.integers(1<<29))
        if filename.exists():continue
        if available()<a.guard-1100:guard(a.guard-500)
        n=dll.paired26(seed,num,ids.ctypes.data,hist.ctypes.data,weights.ctypes.data,temp.ctypes.data,a.horizon,a.reps,a.cap,*(w.ctypes.data for w in buf))
        assert 0<n<=size,n
        x,h,y,meta=(w[:n]for w in buf);p=y[:,0]
        v=p.max(1)-p[np.arange(n),meta[:,5]]
        assert np.isfinite(x).all()and np.isfinite(y).all()
        tmp=out/f'temp-{os.getpid()}.npz'
        np.savez_compressed(tmp,x=x.astype('f2'),h=h.astype('f2'),y=y.astype('f2'),meta=meta.astype('int16'))
        tmp.replace(filename)
        print(a.tag,j,n,'alts',round(float((p>-50).sum()/n),2),'headroom',round(float(v.mean()),3),'busy',round(float(meta[:,6].mean()),2),'time',round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('m',type=int);p.add_argument('tag');p.add_argument('--suffix',default='')
    for k,v in dict(n=72,chunks=32,positions=18,horizon=70,reps=2,cap=5,seed=515733,guard=5050,low=.84,high=1.15).items():p.add_argument('--'+k,type=type(v),default=v)
    execute(p.parse_args())
