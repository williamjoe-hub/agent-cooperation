"""Re-evaluate the memoized archive, preserving the original full panel and its scores."""
from run17 import *
if __name__=='__main__':
    suite=sys.argv[1]
    assert suite in ('fresh','mix')
    if 'stats' not in sys.argv:
        run('fast/src',suite,int(sys.argv[2]))
    a,b=[read(R/'logs'/f'{side}-{suite}.json') for side in ('src','fast')]
    assert a['archive']==freeze(R/'src') and b['archive']==freeze(R/'fast/src')
    assert all(a[k]==b[k]for k in ('design','script','partners','eval','arena','maps','suite'))
    assert len(a['rows'])==120
    fields=('map','partner','role','orders','seeds0','seeds1','env_seeds','swap_starts','random_spawn')
    for x,y in zip(a['rows'],b['rows'],strict=True):
        assert all(x[z]==y[z]for z in fields),(x['map'],x['partner'],x['role'])
        assert len(y['orders'])==16
    timing={f:max(r[f]for r in b['rows']) for f in ('max_batch_seconds','act_seconds','init_seconds')}
    checks=dict(archive=b['archive'],baseline=a['archive'],n=1920,source=sha(Path(__file__)),tests=fields,
                before=sum(r['act_seconds']for r in a['rows']),after=sum(r['act_seconds']for r in b['rows']),maximum=timing)
    save(R/'logs'/f'equal-{suite}.json',checks)
    print(checks)
