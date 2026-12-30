"""Keep only states reached in on- and off-policy simulations with training collaborators."""
from wharffit30 import *
from wharfscore30 import choose,load
import ctypes as c
def extract(a):
    budget(a.guard)
    key=a.tag+'2s0'
    directory=HOME/'tidal'/key
    k,t,act=load(directory,2)
    layers=choose(t,a.scheme)
    assert k['side']==0
    actors=list(dict.fromkeys(roster(2,'join')+roster(2,'pass')+roster(2,'pure')))
    tr.file=locate
    bridge=c.CDLL(str(P/'wharfsim30.dll'))
    I=c.c_int;U=c.c_void_p
    for name,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
               ('play30',[I,U,U,U,U,U,I,I,U,I,U,U,I,U,I,I,U,I],I)]:
        f=getattr(bridge,name);f.argtypes=args;f.restype=ret
    pos=tr.setup(bridge,2,actors)
    p=np.sort(pos,axis=1)
    k0=pos[:,0]//4%5>2
    pos[k0]=pos[k0,::-1]
    assert (pos[:,0]//4%5<2).all()and (pos[:,1]//4%5>2).all()
    rng=np.random.default_rng(a.seed)
    n=192
    sa,sb=np.array(k['si'],'i'),np.array(k['qi'],'i')
    cells=np.array(k['boxes'],'i')
    data=np.zeros((n,400,24),'i2')
    meta=np.zeros((n,3),'i2')
    data[:,0,2:4]=1;data[:,0,4:6]=23
    results=np.zeros((n,6),'i2');keys=np.full((n,400),-1,'i')
    gathered=[];means=[]
    t0=time.perf_counter()
    for j in range(a.rounds):
        if not j%15:budget(2350)
        data[:,0,:2]=pos[rng.integers(0,len(pos),n)]
        meta[:,0]=rng.integers(0,2,n);meta[:,1]=rng.integers(0,len(actors),n)
        u=rng.random((n,400),dtype='f')
        status=bridge.play30(n,meta.ctypes.data,u.ctypes.data,data.ctypes.data,sa.ctypes.data,sb.ctypes.data,
             k['nv'],k['nt'],act.ctypes.data,k['states'],layers.ctypes.data,results.ctypes.data,0,keys.ctypes.data,
             3,len(cells),cells.ctypes.data,int(rng.integers(1,1<<30)))
        assert status==0 and keys.min()>=0 and keys.max()<act.size
        gathered.append(np.unique(keys))
        means.append(np.mean(results[:,0].reshape(-1,3),axis=0))
        if j%20==19:print(a.tag,j+1,np.mean(means,axis=0).round(2),round(time.perf_counter()-t0,2))
    keys=np.unique(np.concatenate(gathered))
    target=P/f'wharf30_{a.name}.npz'
    assert not target.exists()
    np.savez_compressed(target,si=np.array(k['si'],'i2'),qi=np.array(k['qi'],'i2'),boxes=cells,nt=k['nt'],nv=k['nv'],
                        layers=layers*k['states'],keys=np.diff(keys.astype('u4'),prepend=np.uint32(0)),act=act.ravel()[keys]&7)
    desc=dict(config=vars(a),episodes=n*a.rounds,train=np.mean(means,axis=0).tolist(),entries=len(keys),archive=sha(target),
              table=sha(directory/'model.json'),peers={name:sha(locate(2,name))for name in actors},seconds=time.perf_counter()-t0,
              code=memo([P/'wharfscore30.py',P/'wharfsim30.cpp',P/'wharfsim30.dll',Path(__file__),P/'wharffit30.py']))
    save(target.with_suffix('.json'),desc)
    print(a.tag,len(keys),'states',target.stat().st_size,'bytes',desc['archive'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('name');p.add_argument('--seed',type=int,default=6238194)
    p.add_argument('--rounds',type=int,default=60);p.add_argument('--scheme',type=int,default=3)
    p.add_argument('--guard',type=int,default=3050);extract(p.parse_args())
