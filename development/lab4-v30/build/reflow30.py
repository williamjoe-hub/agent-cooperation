"""Policy-dependent transition fitting for public two-room play. No validation teammates in the fit."""
from twinfit30 import *
def load():
    dll=c.CDLL(str(P/'reflow30.dll'))
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),('duoInit',[U],I),
        ('duoGraph',[I,I,U,F],I),('duoSolve',[I,F,U,U,U],F),('reflow30',[I]*4+[U]*3+[I,U,F,F,U],I),('watch30',[I]*3+[U]*6,I)]:
        fn=getattr(dll,name);fn.argtypes=args;fn.restype=ret
    return dll
def inputs(start,a,team,side,rng):
    x=np.empty((a.games,4),'i')
    x[:,0]=np.arange(len(x))%2
    x[:,1]=rng.integers(len(team),size=len(x))
    for i in [0,1]:
        y=start[((start[:,i]//4%9>4)==side)]
        mask=x[:,0]==i
        x[mask,2:]=y[rng.integers(len(y),size=int(mask.sum()))]
    return x
def train(a):
    dll=load();side=a.side;rng=np.random.default_rng(a.seed)
    src=OUT/a.parent/f's{side}.npz'
    old=read(src.with_suffix('.json'))
    assert old['archive']==sha(src)
    with np.load(src)as f:
        prob=np.maximum(.0003,f['common'].astype('f')/255)
        pol=np.ascontiguousarray(f['actions'])
        limits=np.ascontiguousarray(f['ticks'],'i')
        dims=f['dims'].tolist()
    prob/=prob.sum(1,keepdims=True)
    team=roster(a.group)
    if a.older:
        team+=[n for n in tr.names(3,'raw') if tr.file(3,n).exists() and all(not (R27/'studies'/f/'base'/f'3-{n}.json').exists()for f in ('chalk','burn','stove'))]
    assert all(not (R27/'studies/chalk/base'/f'3-{n}.json').exists()for n in team)
    budget(a.guard)
    start=tr.setup(dll,3,team)
    slots=np.full((2,4,180),-1,'i')
    assert tuple(dims)==divmod(dll.duoInit(slots.ctypes.data),1000)
    conf=dict(cfg=vars(a),team={n:sha(tr.file(3,n))for n in team},base=sha(src),code=memo([Path(__file__),P/'reflow30.cpp',P/'reflow30.dll',P/'twins30.cpp',P/'twinfit30.py',D26/'act/prefix25.h',D26/'coach/gym24.cpp',OLDB/'train27.py']))
    print(a.name,len(team),flush=True)
    n=prob.shape[0]
    labels=np.zeros_like(prob)
    rec=[];t0=time.perf_counter()
    for epoch in range(1,a.rounds+1):
        root=OUT/(a.name+str(epoch))
        dst=root/f's{side}.npz';assert not dst.exists()
        root.mkdir(exist_ok=True,parents=True)
        budget(a.guard)
        labels*=a.discount
        init=inputs(start,a,team,side,rng)
        result=np.zeros(a.games,'i')
        seed=int(rng.integers(1,1<<30))
        assert dll.reflow30(side,seed,a.games,n,init.ctypes.data,pol.ctypes.data,limits.ctypes.data,len(limits),labels.ctypes.data,a.explore/epoch,a.temp,result.ctypes.data)==len(result)
        kernel=labels+a.strength*prob
        kernel/=kernel.sum(1,keepdims=True)
        sums=np.sum(labels,1)
        rec.append(dict(epoch=epoch,seed=seed,steps=a.games*400,orders=result.tolist(),coverage=int((sums>=2).sum())))
        print('visit',side,epoch,round(float(result.mean()),4),rec[-1]['coverage'],round(time.perf_counter()-t0,1),flush=True)
        for role in range(2):
            budget(a.guard)
            dll.duoGraph(side,role,kernel.ctypes.data,a.idle)
            val=np.zeros(n,'f');scratch=np.zeros_like(val);previous=0
            for j,t in enumerate(limits):
                dll.duoSolve(int(t)-previous,a.gamma,val.ctypes.data,scratch.ctypes.data,pol[role,j].ctypes.data)
                previous=int(t)
        assert np.isfinite(val).all()and pol.max()<6
        np.savez_compressed(dst,states=slots.astype('i2'),dims=np.array(dims,'i'),ticks=limits,actions=pol)
        save(dst.with_suffix('.json'),dict(config=conf,epochs=rec,archive=sha(dst),seconds=time.perf_counter()-t0))
        print(root.name,'frozen',round(time.perf_counter()-t0,1),flush=True)
def assess(a):
    from peers28 import file
    side=a.side;peers=[];x=[];u=[];idx=[];base=[];group=[];paths=[]
    for pool in ['chalk','stove']:
        for f in sorted((HOME/'studies'/pool/'islet').glob('3-*.npz')):
            rep=read(f.with_suffix('.json'));name=rep['name'];label=rep['group']
            if label in ('bc','rule')or name.startswith(('live64','live65','live66','live67','live70')):continue
            path=file(3,name)
            assert sha(path)==rep['cfg']['peer']
            with np.load(f)as d:rows=d['tr']
            for i,cups in enumerate(rows):
                for j,item in enumerate(cups):
                    if int(item[0,0]//4%9>4)!=side:continue
                    t=max(a.start,int((item[:,18]==0).argmax())+1)
                    idx.append((i,len(peers),t,side));base.append(int(item[:,10].sum()))
                    u.append(np.random.default_rng(rep['seeds'][j]+2-i).random(400))
                    group.append('stove'if pool=='stove'else label);x.append(item)
            peers.append(name);paths.append(path)
    dll=load()
    tr.file=lambda m,n:paths[peers.index(n)]
    slots,dims=labels(dll,peers)
    base=np.array(base);group=np.array(group);idx=np.array(idx,'i')
    u=np.array(u,'f');x=np.array(x,'i2')
    for name in a.tags:
        src=OUT/name/f's{side}.npz'
        if not src.exists():continue
        assert sha(src)==read(src.with_suffix('.json'))['archive']
        with np.load(src)as f:
            pol=f['actions'];limits=f['ticks']
            assert np.array_equal(slots,f['states'])
        result=np.zeros((len(x),4),'i')
        status=dll.watch30(len(x),pol.shape[2],len(limits),limits.ctypes.data,pol.ctypes.data,idx.ctypes.data,x.ctypes.data,u.ctypes.data,result.ctypes.data)
        assert 0<=status<40,status
        delta=result[:,0]-base
        print(name,side,len(x),'net',int(delta.sum()),'dry',int(np.sum(result[:,2]>0)),*[str(k)+'%+d'%delta[group==k].sum()for k in sorted(set(group))],flush=True)
        np.savez_compressed(src.with_name(f'check{side}-{a.start}.npz'),idx=idx,group=group,peers=peers,base=base,result=result)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('side',type=int)
    subs=ap.add_subparsers(dest='task')
    trn=subs.add_parser('train')
    trn.add_argument('name');trn.add_argument('parent');trn.add_argument('group')
    for k,v in dict(games=4900,seed=2654237,rounds=4,strength=9.,temp=1.,explore=.015,discount=.78,gamma=.994,idle=.00012,guard=3025).items():trn.add_argument('--'+k,type=type(v),default=v)
    trn.add_argument('--older',action='store_true')
    te=subs.add_parser('eval');te.add_argument('tags',nargs='+');te.add_argument('--start',type=int,default=8)
    a=ap.parse_args()
    if a.task=='train':train(a)
    else:assess(a)

