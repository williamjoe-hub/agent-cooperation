"""Replay all changed boards, preserving the untouched rows and explicit provenance."""
from lab23 import *
import run23
from tempfile import TemporaryDirectory
import multiprocessing as mp
from dynamics import initial
from copy import deepcopy
F=R/'revised'
def boards():
    z=read(F/'logs/integration.json')
    assert z['parent']==freeze(R/'src') and z['archive']==freeze(F/'src')
    assert z['script']==sha(D/'refine23.py')
    with zipfile.ZipFile(R/'oj.zip')as u,zipfile.ZipFile(F/'oj.zip')as v:
        assert u.namelist()==v.namelist() and [n for n in u.namelist() if u.read(n)!=v.read(n)]==['response23.py']
    return z
def compare(n):
    info=boards()
    with TemporaryDirectory()as t:
        src=Path(t).resolve()
        with zipfile.ZipFile(F/'oj.zip')as z:z.extractall(src)
        jobs=[(src,k,i,public()[i],info['archive'])for k in ('fresh','mix')for i in info['boards']]
        with mp.get_context('spawn').Pool(n,maxtasksperchild=1)as pool:
            for (_,k,i,_,_),row in zip(jobs,pool.imap(run23.one,jobs),strict=True):
                assert len(row['rows'])==7
                save(F/'logs'/f'{k}-{i}.json',dict(row,script=sha(D/'run23.py'),design=sha(D/'design.json')))
                print(k,i,[x['mean']for x in row['rows']],flush=True)
def combine(k):
    info=boards()
    old=read(R/'logs'/f'src-{k}.json')
    assert old['archive']==info['parent']
    with np.load(R/'src/response23.npz')as pack:
        for j,m in enumerate(old['maps']):
            hit=[i for i in info['boards'] if np.array_equal(initial(m,1)['objects'],pack['map'+str(i)])]
            assert hit==([j] if j in info['boards'] else [])
    result=deepcopy(old)
    for i in info['boards']:
        data=read(F/'logs'/f'{k}-{i}.json')
        assert data['sig']==info['archive'] and data['design']==old['design'] and data['script']==old['script']
        for a,b in zip(old['rows'][7*i:7*i+7],data['rows'],strict=True):
            assert all(a[t]==b[t]for t in ('map','partner','role','seeds0','seeds1','env_seeds'))
        result['rows'][7*i:7*i+7]=data['rows']
        result['seconds'][i]=data['seconds']
    result.update(archive=info['archive'],replayed=448,reused=1472,wall=None,other_archive=old['archive'],method='Differential replay. Only four public boards can enter the revised branch. Reuse identical code paths elsewhere.')
    save(R/'logs'/f'revised-{k}.json',result)
if __name__=='__main__':
    if 'combine' not in sys.argv:compare(int(sys.argv[1]))
    for k in ('fresh','mix'):combine(k)

