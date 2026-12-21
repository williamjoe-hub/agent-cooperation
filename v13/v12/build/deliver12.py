"""Package the release, excluding caches, obsolete ZIP files and temporary traces."""
from lab12 import *
import re
draft='--draft' in sys.argv
dest=D/'draft12.zip' if draft else R/'reproduction.zip'
def accepted(p):
    if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts or 'cache' in p.parts:return False
    if p.suffix=='.txt':return p.name=='manifest.txt'
    return p.suffix in ('.py','.npz','.pdf','.json','.jsonl','.html','.md','.csv','.cpp','.tex')
wanted=set()
for f in ['README.md','report.tex','metadata.tex','NOTICE.txt','THIRD_PARTY_LICENSE_JAXMARL.txt','public-maps.json']:
    if not draft or (R/f).is_file():wanted.add(R/f)
for sub in ['src','logs','figures','build/layout12','build/solo12','build/drift12','build/transfer12','build/newring12']:
    for p in (R/sub).rglob('*'):
        if p.parent.name=='transfer12' and p.name not in ['respond.json','trial.json','runner.py','adaptive12.py','compare.py','respond.jsonl','trial.jsonl']:continue
        if p.name in ('local.json','guided.json','spliced.json','target.json','try2.json','try3.json','try4.json'):continue
        if accepted(p):wanted.add(p)
for p in D.iterdir():
    if p.name in ('maketex.py','first12.py') or not accepted(p) or re.search(r'-[0-9]+-',p.name):continue
    wanted.add(p)
if not draft:
    sig=freeze(R/'src')
    assert sig==read(R/'logs/integration.json')['archive']
    assert sig==read(R/'logs/verify.json')['archive_sha256']==read(R/'logs/pinned-fresh.json')['archive_sha256']
    assert all(o['archive']==sig for o in read(R/'logs/summary.json').values())
    assert sig[:24] in (R/'report.tex').read_text(encoding='utf8')
def write(z,key,payload):
    assert not key.startswith('/') and '..' not in key.split('/')
    if key.endswith('.py'):compile(payload,key,'exec')
    if key.endswith('.json'):json.loads(payload)
    if key.startswith('build/') and key.endswith('.jsonl'):
        for line in payload.splitlines():
            if line.strip():json.loads(line)
    item=zipfile.ZipInfo(key,(2026,1,1,0,0,0))
    item.create_system=3
    item.external_attr=0o100644<<16
    z.writestr(item,payload,compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(dest,'w') as z:
    if P11==R/'v11':
        for p in sorted(P11.rglob('*')):
            if p.is_file() and p.suffix not in ('.zip','.pyc','.exe','.bin') and '__pycache__' not in p.parts and 'cache' not in p.parts:
                write(z,p.relative_to(R).as_posix(),p.read_bytes())
    else:
        with zipfile.ZipFile(P11/'reproduction.zip') as old:
            for n in sorted(old.namelist()):write(z,'v11/'+n,old.read(n))
    for p in sorted(wanted):
        assert p.is_file() and not p.is_symlink(),p
        write(z,p.relative_to(R).as_posix(),p.read_bytes())
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(set(p.casefold() for p in z.namelist()))==len(z.namelist())
    for k,h in read(R/'logs/integration.json')['files'].items():
        assert hashlib.sha256(z.read('src/'+k)).hexdigest()==h
    print('Archive',len(z.namelist()),dest.stat().st_size,sha(dest))



