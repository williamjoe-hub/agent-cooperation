from pathlib import Path
import sys,time,os
W=Path(__file__).resolve().parent
SRC=W.parent/'base'
BUILD=W.parents[1]/'lab4-v25'/'build'
sys.path[:0]=[str(W),str(SRC),str(BUILD),str(BUILD/'shared')]
from bench25 import *
import submission
assert Path(submission.__file__).parent==SRC
trainlist=['live0-32','live0-128','live1-64','live1-160','live3-96','live4-128','live64-96','pg24_11','pg24_13','pg24_15','pg24_19','pg24_22','wide-3-200','wide-4-200','scratch-0-96','scratch-1-96','supply-0-168','serve-0-168','live1-0','live4-64']
rulelist=list(RULES)
warmset=[f'pg_aurora_{v}'for v in range(8)]+[f'pg_mosaic_{v}'for v in range(8)]+[f'pg_garden_{v}'for v in range(6)]
bcset=[f'bc_{v}'for v in 'amber opal slate lagoon kiwi quartz jade lake ocean'.split()]
indset=[f'mate{v}-{h}'for v in (0,1)for h in (0,32,64,96,128)]
import bench25
def file(m,n):
    if n.startswith("pg_"):
        tag=n[3:]
        folder=(BUILD.parent if tag.startswith("aurora_") else V.parent if tag.startswith(("mosaic_","garden_")) else W.parent)
        assert tag.startswith(("aurora_","mosaic_","garden_","fire_","light_"))
        return folder/'rooms'/'stockroom'/tag/'rl9.npz'
    if n.startswith("mate"):
        g,h=n[4:].split('-')
        return W/'partners'/f'peer_{m}_{g}'/f'net{h}.npz'
    return orig(m,n)
orig=bench25.file
bench25.file=file
def local26(n,m,seeds,i):
    if n.startswith("meteor_"):
        import meteor26
        return meteor26.peer(n,seeds,i)
    if os.getenv('QUICK') and n in RULES:
        from quickrule import Rule
        return Rule(n,m,seeds,i)
    if n.startswith("bc_"):
        sys.path.append(str(V))
        import hold24
        sys.path[:0]=[str(W),str(SRC)]
        peer=hold24.peer(n[3:]);peer.reset(seeds,i)
        return peer
    return Local(n,m,seeds,i)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tag')
    p.add_argument('--names',nargs='+',default=['dev'])
    p.add_argument('--n',type=int,default=8);p.add_argument('--seed',type=int,default=9312832)
    p.add_argument('--light',action='store_true')
    a=p.parse_args()
    guard(4200)
    src=SRC
    if a.tag!='base':
        if a.tag.startswith('tray'):
            if a.tag=='tray1':import chamber26
            elif a.tag=='tray2':import courtyard26 as chamber26
            elif a.tag=='tray3':import mezzanine26 as chamber26
            elif a.tag=='tray4':import revive26 as chamber26
            else:import quay26 as chamber26
            original=submission.Episode.act
            def active(e,o):
                if e.surface24==9:return chamber26.control(e,o,submission.Episode.prior25)
                return original(e,o)
            submission.Episode.act=active
        elif a.tag.startswith('test-'):
            import branch26
            branch26.install(a.tag)
        elif a.tag.startswith('hook-'):
            import hook26
            hook26.install(a.tag)
        elif a.tag.startswith('x-'):
            import scout26
            scout26.install(a.tag)
        else:
            import patch26
            patch26.install(a.tag)
    agent=submission.Agent(src)
    folder=W/'studies'/a.name/a.tag
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for group in a.names:
        for peer in {'pg':warmset,'bc':bcset,'extra':indset,'dev':trainlist+rulelist,'warm':trainlist,'rule':rulelist}.get(group,[group]):
            tgt=folder/f'9-{peer}.json'
            if not tgt.exists():
                guard(4200)
                tic=time.perf_counter();cpu=time.process_time()
                r,h=run_one(agent,local26,9,peer,a.n,a.seed,not a.light)
                if h is not None:np.savez_compressed(tgt.with_suffix('.npz'),tr=h)
                r.update(elapsed=round(time.perf_counter()-tic,3),cpu=round(time.process_time()-cpu,3),seed=a.seed)
                save(tgt,r)
            else:
                r=read(tgt)
                assert r['n']==a.n and r['seed']==a.seed
            rows.append(r)
            y=np.array(r['orders']);print(a.tag,peer,round(np.mean(y),3),y.sum(),(y==0).sum(),r.get('cpu'),r['elapsed'],flush=True)
    print('ALL',len(rows),round(np.mean([r['orders']for r in rows]),4))





