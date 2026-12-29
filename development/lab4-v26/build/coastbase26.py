"""Fixed paired probes on separated procedural maps."""
from bench25 import *
import bench25,coastmates25 as water
from exotic25 import bob
from relaymates import terrain
def names(j):
    return ['live%d-%d'%(water.policy(j),e) for e in (0,32,64)]+[list(RULES)[j%3],['jade','lake','ocean'][j%3],['ocean','jade','lake'][j%3]]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tag');p.add_argument('j',nargs='+',type=int)
    p.add_argument('--groups',nargs='+',type=int,default=range(6));p.add_argument('--n',type=int,default=5)
    p.add_argument('--seed',type=int,default=15626720);p.add_argument('--guard',type=int,default=3550)
    args=p.parse_args();guard(args.guard)
    src=init_src(args.tag);sys.path.insert(0,str(src))
    if args.tag.startswith('test-'):
        from patches26 import install
        install(args.tag[5:])
    from submission import Agent
    ref=archive(src)
    sys.path.append(str(V))
    import hold24
    import bay26
    sys.path[:0]=[str(src),str(D)]
    agent=Agent(src)
    for j in args.j:
        m=water.make(j);layout=terrain(m)
        bench25.public=lambda:{m:layout}
        geom=kitchen(initial(layout,38))
        assert geom.bridge and bay26.arrangement(geom)
        folder=R/'studies'/args.name/args.tag;folder.mkdir(parents=True,exist_ok=True)
        sums=[]
        for idx in args.groups:
            name=names(j)[idx]
            tgt=folder/f'{m}-{name}.json'
            params=dict(agent=ref,peer=name,geometry=layout['map_hash'],seed=args.seed,n=args.n,script=sha(__file__))
            if tgt.exists():
                r=read(tgt);assert r['cfg']==params,tgt
            else:
                guard(args.guard-650)
                tic=time.perf_counter()
                r,hist=run_one(agent,bob if idx>=4 else Local,m,name,args.n,args.seed,True)
                np.savez_compressed(tgt.with_suffix('.npz'),tr=hist)
                r.update(cfg=params,elapsed=round(time.perf_counter()-tic,3))
                save(tgt,r)
            sums.append(r['orders'])
            print(args.tag,j,m,name,round(np.mean(r['orders']),3),'zero',(np.array(r['orders'])==0).sum(),'hits',np.sum(r['hits'],axis=(0,1)).tolist(),'wall',r['elapsed'],flush=True)
        print('done',j,round(np.mean(sums),3),flush=True)
if __name__=='__main__':main()
