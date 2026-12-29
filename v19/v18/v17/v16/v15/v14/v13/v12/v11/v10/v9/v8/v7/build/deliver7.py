"""Package the V7 project without build caches, native binaries or machine paths."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from hashlib import sha256
import sys,json
from recheck7 import check_source
R=Path(__file__).resolve().parents[1]
draft='--draft' in sys.argv
def sha(p):return sha256(p.read_bytes()).hexdigest()
files,signature=check_source()
items={R/p for p in """metadata.tex report.tex compare.html README.md NOTICE.txt
THIRD_PARTY_LICENSE_JAXMARL.txt public-maps.json logs/manifest.txt
build/verify7.txt build/check_stable.py build/polish7.py build/stats_polish.py build/runtime_stable.py build/novel_stable.py
stable/selection.json stable/summary.json stable/verify.json stable/runtime.json stable/novel.json stable/tests.json build/readme7.py build/novel7.py build/check_latency7.py build/integrate7.py build/evaluate7.py
build/scores7.py build/report7.py build/runtime7.py build/chart7.py build/deliver7.py
build/rebuild7.py build/recheck7.py build/replay7.json build/replay7.template.html build/replay7.py
build/self7/run.py build/self7/flows.cpp build/self7/merge.py build/self7/batch.json
build/self7/bneck.json build/self7/skills7.json build/self7/README.md""".split()}
for d in ('v6','src','figures','build/expert7','build/graph7','build/orbit7'):
    for p in (R/d).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix.lower() not in {'.csv','.gz','.md','.pdf','.py','.tex','.npz','.cpp','.html','.yml','.txt','.json'}:continue
        if d.startswith('build/') and p.suffix in ('.txt','.npz'):continue
        items.add(p)
for k in ('rules7','zoo7','neural7','summary7','novel7','runtime7','verify-latency7','verify'):
    items.add(R/'logs'/(k+'.json'))
if draft:
    items={f for f in items if f.is_file()}
else:
    assert (R/'figures/cross7.pdf').is_file()
    assert signature[:24] in (R/'report.tex').read_text(encoding='utf8')
    for n in ('verify','runtime7','verify-latency7'):
        assert json.loads((R/'logs'/(n+'.json')).read_bytes())['archive_sha256']==signature
    assert json.loads((R/'logs/summary7.json').read_bytes())['archive']==signature
    other=sha(R/'stable/oj.zip')
    assert other[:24] in (R/'report.tex').read_text(encoding='utf8')
    assert other in (R/'README.md').read_text(encoding='utf8')
    for name in ['selection','summary','verify','runtime','novel','tests']:
        data=json.loads((R/'stable'/(name+'.json')).read_bytes())
        assert data.get('archive_sha256',data.get('archive'))==other
out=R/('build/draft7.zip' if draft else 'reproduction.zip')
with ZipFile(out,'w',compression=ZIP_DEFLATED) as z:
    for p in sorted(items):
        assert p.is_file() and not p.is_symlink(),p
        key=p.relative_to(R).as_posix()
        payload=p.read_bytes()
        if p.suffix=='.py':compile(payload,key,'exec')
        if p.suffix=='.json':json.loads(payload)
        f=ZipInfo(key,(2026,1,1,0,0,0))
        f.create_system=3;f.external_attr=0o100644<<16
        z.writestr(f,payload,compress_type=ZIP_DEFLATED)
with ZipFile(out) as z:
    assert z.testzip() is None
    assert len(items)==len(set(n.casefold() for n in z.namelist()))
    assert all(z.read('src/'+n)==payload for n,payload in files.items())
    assert all(n.count('/')<24 and not n.startswith('/') for n in z.namelist())
    print(len(items),'files',sum(i.file_size for i in z.infolist()),'uncompressed')
print(out.name,out.stat().st_size,sha(out))


