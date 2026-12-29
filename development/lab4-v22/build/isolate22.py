"""Sample concurrent simulator jobs. Each policy subprocess is pinned to one distinct logical CPU."""
from pinned22 import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,ctypes
def affinity():
    c=ctypes
    k=c.windll.kernel32
    mask,system=c.c_size_t(),c.c_size_t()
    proc=c.c_void_p(-1)
    assert k.GetProcessAffinityMask(proc,c.byref(mask),c.byref(system))
    slot=(multiprocessing.current_process()._identity[-1]-1)%4
    bits=[1<<j for j in range(64)if (1<<j)&mask.value]
    assert len(bits)>=12
    chosen=bits[:4]+[bits[5+2*slot],bits[6+2*slot]]
    assert k.SetProcessAffinityMask(proc,c.c_size_t(sum(chosen)))
def replay(job):
    directory,source,key,index,criteria,spec,row=job
    harness=load_harness()
    result=harness.replay(directory,(source,key,spec,row,[v for _,v in criteria]),HORIZON,os.environ.copy())
    assert result['orders_verified'] and result['orders']==row['orders']
    result.update(reasons=[l for l,_ in criteria],index=index,split=row['split'],family=row['family'])
    return result
if __name__=='__main__':
    staged='--stage' in sys.argv
    q=R/'revised' if staged else R
    src=R/'logs'/('revised-fresh.json' if staged else 'src-fresh.json')
    if '--release' in sys.argv:q=R/'release';src=R/'logs/release-fresh.json'
    summary=read(src);sig=freeze(q/'src')
    validate(summary,sig)
    maps={s['id']:s for s in summary['maps']}
    with TemporaryDirectory()as temp:
        with ZipFile(q/'oj.zip')as f:f.extractall(temp)
        tasks=[(Path(temp).resolve(),'src-fresh',sha(src),i,c,maps[summary['rows'][i]['map']],summary['rows'][i]) for i,c in select(summary['rows']).items()]
        with ProcessPoolExecutor(4,initializer=affinity)as pool:rows=list(pool.map(replay,tasks))
    assert freeze(q/'src')==sig and sha(src)==tasks[0][2]
    report=dict(version=q.name,archive_sha256=sig,source_sha256=sha(src),script_sha256=sha(Path(__file__)),harness_sha256=sha(HARNESS),
                python=platform.python_version(),numpy=np.__version__,limits=LIMITS,rows=rows)
    report['summary']=dict(episodes=len(rows)*N,max_wall={metric:max(r['wall'][metric]for r in rows)for metric in LIMITS},
                           peak_working_set_mib=max(r['peak_working_set_mib']for r in rows),alerts=sum(len(r['alerts'])for r in rows))
    save(q/'logs/pinned-fresh.json',report)
    print(report['summary'])


