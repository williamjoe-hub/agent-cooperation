"""Self-distill complementary tactics on procedural training layouts, with common random numbers."""
from pierdemo30 import *
import navcatalog30 as nc,navscore30 as traffic,worldscore29 as simple
def catalogue():
    cat=nc.Catalog(argparse.Namespace(seed=3791,group='all',maps=160,begin=160,interval=500))
    cat.addready(0)
    assert len(cat.ids)==len(set(cat.ids))==256
    return cat.ids
DIR=HOME/'teaching'/'charts'
def produce(args):
    traffic.AC=BUILD/"nets"
    src=catalogue()
    DIR.mkdir(parents=True,exist_ok=True)
    nets={}
    spec={0:[(simple,'meadow2000',1),(traffic,'buoy4500',1)],1:[(simple,'shoal4800',1),(traffic,'buoy2700',1)],
          2:[(traffic,'summitpass1200',1),(traffic,'stream4500',1)],4:[(simple,'cliff1200',2),(traffic,'stream4200',1)]}
    libs={q:q.simulator()for q in (simple,traffic)}
    maps=[m for m in src if m%5 in args.families]
    assert len(set(maps))==len(maps)
    begin=time.perf_counter()
    for i,m in enumerate(maps[args.fold::args.stride]):
        n=args.n;f=DIR/f'{m}.npz'
        if f.exists():
            assert read(f.with_suffix('.json'))['archive']==sha(f)
            continue
        budget(2500)
        stub=nc.terrain(m);paths=src[m]
        k=tr.kitchen(tr.initial(stub,19))
        pack=nc.config(stub,paths,132)
        assert len(pack[1])<=81,(m,len(pack[1]))
        rng=np.random.default_rng(args.seed+97*m)
        sides=np.arange(n)%2;ids=np.zeros((n,3),'i2')
        ids[:,0]=sides;ids[:,1]=rng.integers(0,len(paths),n)
        init=pack[-1][rng.integers(0,len(pack[-1]),n)]
        init[sides==1]=init[sides==1,::-1]
        steps=np.zeros((n,400,24),'i2')
        steps[:,0,:2]=init;steps[:,0,2:4]=1;steps[:,0,4:6]=23
        u=rng.random((n,400),dtype='f');picks=[];result=[];info={}
        for sim,tag,view in spec[m%5]:
            dll=libs[sim]
            if tag not in nets:nets[tag]=sim.policy(tag)
            pol,digest=nets[tag];info[tag]=digest
            nc.enable(dll,pack)
            form=tuple(np.ascontiguousarray(x,'i')for x in sim.frames(k,view))
            ptr=dll.forms29(len(form[0]),*(x.ctypes.data for x in (*form,pol)))
            end=np.empty((n,6),'i2');actions=np.empty((n,400,4),'i2')
            rc=dll.resumeRef29(n,ids.ctypes.data,u.ctypes.data,steps.ctypes.data,ptr,end.ctypes.data,actions.ctypes.data,1)
            assert rc==0,(m,rc)
            assert np.array_equal(end[:,0],actions[:,-1,2])and np.max(actions[:,:,:2])<=5
            picks.append(actions[:,:,:2]);result.append(end[:,0])
        r=np.stack(result,axis=1)
        best=(r+rng.uniform(size=r.shape)*.22).argmax(1)
        moves=np.stack(picks,axis=1)[np.arange(n),best]
        data=label(k,init,moves)
        np.savez_compressed(f,pair=init,config=ids,data=data,orders=r.max(1),both=r)
        record=dict(m=m,map=stub['map_hash'],peers=memo(paths),nets=info,config=vars(args),archive=sha(f),
                    code=memo([P/'nav30.dll',P/'pierdemo30.py',Path(__file__)]))
        save(f.with_suffix('.json'),record)
        print(i,m,r.mean(0).round(2),round(float(r.max(1).mean()),2),round(time.perf_counter()-begin,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--n',type=int,default=96);a.add_argument('--seed',type=int,default=456167)
    a.add_argument('--fold',type=int,default=0);a.add_argument('--stride',type=int,default=1);a.add_argument('--families',type=int,nargs='+',default=[2,4,1,0])
    produce(a.parse_args())
