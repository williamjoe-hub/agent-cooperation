"""Only rerun the changed one-pot branch. Other maps provably never enter single22.choose."""
from lab22 import *
import shutil,subprocess
from tempfile import TemporaryDirectory
Q22=R/'revised'
F=R/'release'
def build():
    # Route only the short ring and known open board through the stricter
    # confidence test. Restore the entire baseline interface on the single pot.
    src=F/'src'
    src.mkdir(exist_ok=True,parents=True)
    shutil.copytree(R/'src',src,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    (F/'logs').mkdir(exist_ok=True)
    shutil.copy(R/'public-maps.json',F)
    shutil.copyfile(Q22/'src/service22.py',src/'service22.py')
    subprocess.run([sys.executable,'-E','-B',str(src/'freeze.py')],check=True,stdout=subprocess.DEVNULL)
    sig=freeze(src)
    oldsig=freeze(Q22/'src')
    with zipfile.ZipFile(F/'oj.zip')as f,zipfile.ZipFile(Q22/'oj.zip')as g,zipfile.ZipFile(R/'oj.zip')as h:
        assert f.namelist()==h.namelist()
        assert [n for n in f.namelist() if f.read(n)!=h.read(n)]==['service22.py']
        assert [n for n in f.namelist() if f.read(n)!=g.read(n)]==['submission.py']
        assert set(g.namelist())-set(f.namelist())=={'single22.py','single22.npz'}
        assert g.read('submission.py').decode().replace('import single22, service22,','import service22,').replace('        self.single22 = agent.onepot22.get(tuple(map(tuple,obs["objects"])))\n','').replace('        self.onepot22 = single22.load(root / "single22.npz")\n','').replace('            if self.single22 is not None:\n                return single22.choose(self,obs,Episode.v19act)\n','')==f.read('submission.py').decode()
        names=f.namelist();size=sum(i.file_size for i in f.infolist())
    meta=dict(archive=sig,prior=oldsig,script=sha(Path(__file__)),boards=[0],files=len(names),compressed=(F/'oj.zip').stat().st_size,expanded=size)
    print(meta,flush=True)
    save(F/'logs/integration.json',dict(meta,hashes={n:sha(src/n)for n in names}))
def replay(suite):
    import run22
    sig=freeze(F/'src')
    with TemporaryDirectory()as t:
        src=Path(t).resolve()
        with zipfile.ZipFile(F/'oj.zip')as z:z.extractall(src)
        row=run22.one((src,suite,0,public()[0],sig))
    assert len(row['rows'])==7 and sig==freeze(F/'src')
    save(F/'logs'/('single-'+suite+'.json'),dict(row,script=sha(D/'run22.py'),design=sha(D/'design.json')))
    print(suite,[v['mean']for v in row['rows']])
def combine(suite):
    from dynamics import initial
    from copy import deepcopy
    old=read(R/'logs'/f'revised-{suite}.json')
    data=read(F/'logs'/f'single-{suite}.json')
    info=read(F/'logs/integration.json')
    assert data['sig']==freeze(F/'src')==info['archive'] and old['archive']==info['prior']==freeze(Q22/'src')
    assert data['design']==old['design'] and data['script']==old['script']
    # Except for this exact terrain no input is ever passed to single22.choose.
    with np.load(Q22/'src/single22.npz')as pack:
        mask=[np.array_equal(initial(m,1)['objects'],pack['layout'])for m in old['maps']]
    assert mask==[True]+[False]*19
    for a,b in zip(old['rows'][:7],data['rows'],strict=True):
        assert all(a[k]==b[k]for k in ('map','partner','role','seeds0','seeds1','env_seeds'))
    result=deepcopy(old)
    result['archive']=data['sig']
    result['rows'][:7]=data['rows']
    result['seconds'][0]=data['seconds']
    result['wall']=None
    result['method']='Differential comparison. Only cramped_room was replayed from this release. Remaining maps use the unmodified V22-R path.'
    result['replayed']=112
    result['reused']=1808
    result['other_archive']=old['archive']
    save(R/'logs'/f'release-{suite}.json',result)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='build':build()
        if name in ('fresh','mix'):replay(name)
        if name=='combine':
            for suite in ('fresh','mix'):combine(suite)

