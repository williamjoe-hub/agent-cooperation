"""Create a code and data bundle. Excludes reports, caches, executables and personal documents."""
from pathlib import Path
import sys,json,hashlib,zipfile
R=Path(__file__).resolve().parents[1]
D=R/'build'
draft='--draft' in sys.argv
def read(path):return json.loads(path.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dst=D/'draft.zip' if draft else R/'reproduction.zip'
def wanted(key):
    p=Path(key)
    if key in ('build/fit17.py',):return False
    if key.startswith('logs/revised-'):return False
    if key.startswith('build/train/') and p.suffix=='.data':
        return p.name in read(R/'logs/integration.json')['weights']
    if key.startswith('build/train/'):
        if p.name.startswith('dry'):return False
        if p.suffix not in ('.json','.raw'):return False
    if key.startswith('build/graph/') and p.suffix!='.json':return False
    if key in ('build/trunk18.h','build/dockcore18.h'):return False
    return (not set(p.parts)&{'__pycache__','tmp','cache','.git'} and
            p.suffix.lower() in ('.py','.inc','.cpp','.h','.txt','.md','.json','.jsonl','.csv','.npz','.raw','.yml','.html','.js') and
            p.name not in ('report.py',) and not p.is_absolute() and '..' not in p.parts)
def put(z,key,content):
    if not wanted(key):return
    if key.endswith('.py'):compile(content,key,'exec')
    if key.endswith('.json'):json.loads(content)
    info=zipfile.ZipInfo(key,(2026,1,1,0,0,0))
    info.create_system=3
    info.external_attr=0o100644<<16
    z.writestr(info,content,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
def folder(z,path):
    for f in sorted(path.rglob('*')):
        if f.is_file() and not f.is_symlink():
            key=f.relative_to(R).as_posix()
            if wanted(key):put(z,key,f.read_bytes())
sig=read(R/'logs/integration.json')['archive']
if not draft:
    assert sha(R/'oj.zip')==sig==read(R/'logs/verify.json')['archive_sha256']
    assert sig==read(R/'logs/pinned-fresh.json')['archive_sha256']==read(R/'logs/recheck.json')['archive']==read(R/'logs/contrast.json')['archive']
    assert sig==read(R/'logs/cold19.json')['archive']==read(R/'logs/hold-src.json')['archive']
    assert sig==read(D/'validation/v19.json')['archive']
    assert sig==read(D/'validation/trial-v19.json')['archive']
    assert sig==read(R/'logs/outside-src.json')['archive']
    assert sig==read(D/'validation/outside-v19.json')['archive']
    assert sig==read(D/'validation/blind-v19.json')['archive']
    assert sig==read(D/'validation/reserve-v19.json')['archive']
    assert read(R/'logs/integration.json')['base']==read(D/'validation/reserve-v18.json')['archive']
    assert sig==read(R/'logs/rooms-src.json')['archive'] and read(R/'logs/integration.json')['base']==read(R/'logs/rooms-base.json')['archive']
    assert sig==read(D/'validation/final-v19.json')['archive']
    assert sig==read(D/'validation/locked-v19.json')['archive']==read(R/'logs/lastrooms-src.json')['archive']==read(R/'logs/newrooms-src.json')['archive']
    assert all(o['archive']==sig for o in read(R/'logs/summary.json').values())
with zipfile.ZipFile(dst,'w')as z:
    if (R/'v18').is_dir():folder(z,R/'v18')
    else:
        source=R.parent/'lab4-v18/reproduction.zip'
        with zipfile.ZipFile(source)as older:
            assert json.loads(older.read('logs/integration.json'))['archive']==read(R/'logs/integration.json')['base']
            for key in sorted(older.namelist()):put(z,'v18/'+key,older.read(key))
    for root in ('src','logs','build/train','build/validation','build/graph','build/ablation'):folder(z,R/root)
    for file in sorted(D.iterdir()):
        if file.is_file() and file.suffix in ('.py','.json','.npz','.h','.cpp','.inc','.md'):put(z,'build/'+file.name,file.read_bytes())
    for name in ('NOTICE.txt','environment.yml','public-maps.json','requirements-local.txt','requirements-simulator.txt','THIRD_PARTY_LICENSE_JAXMARL.txt','index.html','data.js','viewer.js','replay.html','README.md'):
        if name=='README.md' and draft:continue
        put(z,name,(R/name).read_bytes())
with zipfile.ZipFile(dst)as z:
    assert z.testzip() is None
    assert len({x.casefold() for x in z.namelist()})==len(z.namelist())
    for name,h in read(R/'logs/integration.json')['files'].items():
        assert hashlib.sha256(z.read('src/'+name)).hexdigest()==h
    print(len(z.namelist()),dst.stat().st_size,sha(dst))




