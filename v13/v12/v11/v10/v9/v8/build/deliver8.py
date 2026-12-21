"""Write a portable project. No nested ZIP, compiler output or cache is archived."""
from lab8 import *
import zipfile
draft='--draft' in sys.argv
dest=D/'draft8.zip' if draft else R/'reproduction.zip'
wanted=set()
def add(p):wanted.add(p)
for f in ['README.md','report.tex','metadata.tex','NOTICE.txt','THIRD_PARTY_LICENSE_JAXMARL.txt','public-maps.json','compare.html']:
    if not draft or (R/f).is_file():add(R/f)
for sub in ['src','figures','logs','build/transfer8','build/handoff8','build/gener8','build/replay8','build/repeat','build/fixpass','build/relayfix','build/extend8','refined/src']:
    for p in (R/sub).rglob('*'):
        if 'cache' in p.parts or '__pycache__' in p.parts or not p.is_file():continue
        if p.suffix not in ('.py','.npz','.pdf','.md','.json','.jsonl','.txt','.html','.csv'):continue
        if p.suffix=='.txt' and p.name!='manifest.txt' or p.name.startswith('trace_'):continue
        if p.suffix=='.jsonl' and sub!='build/fixpass':continue
        add(p)
for p in D.iterdir():
    if p.suffix in ('.py','.cpp','.json') and not p.name.startswith('watch'):add(p)
    if p.name in ('early.npz','flex.npz','plain.npz'):add(p)
if not draft:
    assert freeze(R/'src')==read(R/'logs/summary.json')['blind']['archive']
    assert sha(R/'refined/oj.zip')[:24] in (R/'report.tex').read_text(encoding='utf8')
    assert sha(R/'refined/oj.zip')==read(R/'logs/final.json')['repeat']['archive']
    assert (R/'logs/pinned-repeat.json').exists() and (R/'logs/final-verify.json').exists()
    assert (R/'logs/pinned.json').exists() and (R/'logs/verify.json').exists()
def write(z,key,payload):
    assert not key.startswith('/') and '..' not in key.split('/')
    if key.endswith('.py'):compile(payload,key,'exec')
    if key.endswith('.json'):json.loads(payload)
    item=zipfile.ZipInfo(key,(2026,1,1,0,0,0))
    item.create_system=3
    item.external_attr=0o100644<<16
    z.writestr(item,payload,compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(dest,'w') as z:
    if (R/'v7').exists():
        for p in sorted((R/'v7').rglob('*')):
            if p.is_file() and p.suffix not in ('.zip','.pyc','.exe','.bin') and '__pycache__' not in p.parts:
                write(z,p.relative_to(R).as_posix(),p.read_bytes())
    else:
        with zipfile.ZipFile(V.parent/'reproduction.zip') as old:
            for n in sorted(old.namelist()):write(z,'v7/'+n,old.read(n))
    for p in sorted(wanted):
        assert p.is_file() and not p.is_symlink(),p
        write(z,p.relative_to(R).as_posix(),p.read_bytes())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(set(p.casefold() for p in z.namelist()))==len(z.namelist())
    for k,h in read(R/'logs/integration.json')['files'].items():
        assert hashlib.sha256(z.read('src/'+k)).hexdigest()==h
    print('Archive',len(z.namelist()),dest.stat().st_size,sha(dest))
