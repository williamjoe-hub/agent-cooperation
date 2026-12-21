"""Batch all experiments with the same layout per Python worker."""
from play import *
def group(spec):
    g,f,names,modes,n,offset=spec
    jobs=[(g,f,name,mode,n,offset,False) for name in names for mode in modes]
    return [run(j) for j in jobs]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',nargs='+',default=['multiroom','bottleneck'])
    p.add_argument('--modes',nargs='+',default=['base'])
    p.add_argument('--first',type=int,default=921000)
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--names',nargs='+',default=['team','neural','plain'])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--offset',type=int,default=111)
    args=p.parse_args()
    jobs=[(g,f,[name],args.modes,args.n,args.offset) for g in range(args.first,args.first+args.count) for f in args.maps for name in args.names]
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool,(D/(args.tag+'.jsonl')).open('w') as out:
        futures=[pool.submit(group,j) for j in jobs]
        for fut in as_completed(futures):
            res=fut.result()
            for data in res:print(json.dumps(data,separators=(',',':')),file=out,flush=True)
            print(data['g'],data['f'],sum(q['seconds']for q in res),time.perf_counter()-start,flush=True)

