"""Prepare a derivative archive with exact search caching and compare full paired counts."""
from lab21 import *
import run21,subprocess,shutil
def build():
    import accelerate21
    accelerate21.make()
    fast=R/'fast'
    shutil.copytree(R/'src',fast/'src',ignore=shutil.ignore_patterns('__pycache__','*.log'),dirs_exist_ok=True)
    shutil.copyfile(D/'perf/cross.py',fast/'src/cross.py')
    shutil.copyfile(R/'public-maps.json',fast/'public-maps.json')
    (fast/'logs').mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-E','-B',str(fast/'src/freeze.py')],check=True,stdout=subprocess.DEVNULL)
    info=freeze(fast/'src')
    with zipfile.ZipFile(fast/'oj.zip')as a,zipfile.ZipFile(R/'oj.zip')as b:
        assert a.namelist()==b.namelist()
        assert [n for n in a.namelist() if a.read(n)!=b.read(n)]==['cross.py']
    print(info,flush=True)
def check(suite):
    d,e=[read(R/'logs'/f'{key}-{suite}.json')for key in ('src','fast')]
    assert e['archive']==freeze(R/'fast/src') and d['archive']==freeze(R/'src')
    assert d['maps']==e['maps'] and all(e[k]==d[k]for k in ('script','design','partners','arena','eval','suite'))
    assert len(d['rows'])==len(e['rows'])==120
    for x,y in zip(d['rows'],e['rows'],strict=True):
        assert all(x[k]==y[k] for k in ('map','partner','role','orders','mean','seeds0','seeds1','split','family')),(x,y)
    return dict(archive=e['archive'],n=1920,maxbatch=max(r['max_batch_seconds']for r in e['rows']),condition=max(r['act_seconds']for r in e['rows']),load=max(r['init_seconds']for r in e['rows']))
if __name__=='__main__':
    if 'build' in sys.argv:build()
    for key in ['fresh','mix']:
        if key in sys.argv:
            run21.run('fast/src',key,4)
            print(check(key))
    if 'stats' in sys.argv:
        out={name:check(name) for name in ['fresh','mix']}
        print(out)
        assert read(R/'logs/fast-verify.json')['archive_sha256']==out['fresh']['archive']
        for data in ('speedcheck','traces'):
            assert read(R/f'logs/{data}.json')['patch']==sha(R/'fast/src/cross.py')
        assert [r['counts']for r in read(R/'logs/longroom.json')['rows']]==[r['counts']for r in read(R/'logs/speedcheck.json')['rows']]
        save(R/'logs/fast.json',out)

