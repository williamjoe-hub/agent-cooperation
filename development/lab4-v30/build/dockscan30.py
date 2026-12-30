"""Fast screening of restricted station geometries; training layouts only."""
import lattice30 as oracle
from lattice30 import *
import whittle30
def search(a):
    root=BOX/a.name;root.mkdir(parents=True,exist_ok=True)
    tmp=root/('scratch'+str(os.getpid()))
    def write(path,k,layout,queries,**kw):
        kw.update(dishes=a.dishes,food=a.food,early=a.early,orientation=whittle30.sides if a.orient else None)
        write_problem(path,k,layout,queries,**kw)
    oracle.write_problem=write
    for idx in a.maps:
        budget(a.guard)
        assert idx%5 in (0,1,2,3)
        m,roster=spot.getroster('train',idx)
        board=spot.terrain(m)
        obs=[initial(board,78113401+j*12131+m*413)for j in range(a.n)]
        k=kitchen(obs[0])
        pairs=[encode(k,o)[:2]for o in obs]
        path=root/(str(idx)+'.json')
        data=dict(map=board['map_hash'],i=idx,family=board['family'],m=m,starts=[list(p)for p in pairs],cap=a.cap,gap=a.gap,lag=a.lag,food=a.food,early=a.early,dishes=a.dishes,orient=a.orient,
            code=memo([P/'lattice30.py',P/'dockscan30.py',P/'whittle30.py',EXE,Path(stock25.__file__),Path(pick2.__file__)]))
        old={}
        if path.exists():
            old=read(path);d=old.pop('outcomes')
            assert old==data
            old=d
        start=time.perf_counter()
        for label,(sites,cap)in whittle30.select(k).items():
            if label in old:continue
            if a.guard>0 and len(old)%5==0:budget(a.guard)
            out=value(k,pairs,sites,cap,tmp,a)
            old[label]=dict(**out,sites=sites,owned=cap)
            if a.verbose:print(idx,label,out.get('fail')or(f"{out['size']} {np.mean(out['scores']):.3f}"),flush=True)
        save(path,dict(data,outcomes=old))
        allv=[v['scores']for v in old.values()if 'fail' not in v]
        print(idx,m,board['family'],len(old),len(allv),round(np.max(allv,0).mean(),3)if allv else '-',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name')
    p.add_argument('--maps',nargs='+',type=int,default=[i for i in range(160)if i%5!=4])
    p.add_argument('--verbose',action='store_true')
    for arg,val in dict(guard=2440,cap=420000,lag=0,gap=64,n=16,replay=1,dishes=1,food=2,early=21,orient=1).items():p.add_argument('--'+arg,default=val,type=int)
    search(p.parse_args())
