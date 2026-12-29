"""Additional probe for partner behavior cloning and older held-out populations."""
from bench25 import *
def bob(name,m,seeds,i):
    import hold24
    actor=hold24.peer(name);actor.reset(seeds,i)
    return actor
def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tag');p.add_argument('maps',nargs='+',type=int)
    p.add_argument('--groups',nargs='+',default=['plum','tulip','orchid','jade','lake','ocean'])
    p.add_argument('--n',type=int,default=8);p.add_argument('--seed',type=int,default=18506230)
    p.add_argument('--guard',type=int,default=2350)
    args=p.parse_args();guard(args.guard)
    src=init_src(args.tag);sys.path.insert(0,str(src))
    if args.tag.startswith('test-'):
        from patches26 import install
        install(args.tag[5:])
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).parent==src
    ref=archive(src)
    sys.path.append(str(V))
    import hold24
    sys.path[:0]=[str(src),str(D)]
    agent=Agent(src)
    for m in args.maps:
        folder=R/'studies'/args.name/args.tag;folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        for name in args.groups:
            tgt=folder/f'{m}-{name}.json'
            params=dict(agent=ref,peer=name,geometry=public()[m]['map_hash'],seed=args.seed,n=args.n,script=sha(__file__))
            if tgt.exists():
                r=read(tgt)
                assert r['cfg']==params,tgt
            else:
                guard(args.guard-650)
                tic=time.perf_counter()
                r,hist=run_one(agent,bob,m,name,args.n,args.seed,True)
                np.savez_compressed(tgt.with_suffix('.npz'),tr=hist)
                r.update(cfg=params,elapsed=round(time.perf_counter()-tic,3))
                save(tgt,r)
            rows.append(r)
            print(args.tag,m,name,'mean',round(np.mean(r['orders']),3),'total',np.sum(r['orders']),'zero',(np.array(r['orders'])==0).sum(),'hits',np.sum(r['hits'],axis=(0,1)).tolist(),'wall',r['elapsed'],flush=True)
        print('complete',args.tag,m,len(rows),round(np.mean([r['orders']for r in rows]),4),flush=True)
if __name__=='__main__':main()
