"""Collect the narrow training, verification and rebuild closure for V24. No environment or machine binaries."""
from lab24 import *
import tempfile,subprocess,shutil
from auditfinal24 import FINAL,SUITES
from pathlib import PurePosixPath
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
sys.path.insert(0,str(D/'macro'))
import train25
from collections import Counter
def define():
    docs={}
    chain={23:V23,9:legacy.Q,6:V}
    for v in range(10,23):chain[v]=getattr(legacy,'P'+str(v))
    def rel(v):
        return '/'.join(f'v{j}'for j in range(23,max(v,6)-1,-1))
    def target(p):
        if R in p.parents:return p.relative_to(R).as_posix()
        for v,q in chain.items():
            if q in p.parents:return rel(v)+'/'+p.relative_to(q).as_posix()
        raise ValueError(p)
    def add(p,n=None):
        assert p.is_file(),p
        name=n or target(p)
        assert name not in docs or docs[name]==p
        assert not p.is_symlink() and p.suffix.lower()not in ('.dll','.exe','.pyd','.so','.pyc','.tsv')
        assert not PurePosixPath(name).is_absolute() and '..'not in PurePosixPath(name).parts
        docs[name]=p
    def tree(root,deep=True,omit=(),ext=('.py','.cpp','.hpp','.h','.npz','.txt','.json','.md','.log','.zip','.csv','.gz','.dat','.zst','.xz','.patch')):
        it=root.rglob('*')if deep else root.glob('*')
        for p in it:
            if p.is_file()and p.suffix in ext and not set(omit)&set(p.relative_to(root).parts):add(p)
    for p in R.iterdir():
        if p.is_file()and p.name!='SHA256SUMS.txt' and p.suffix in ('.md','.txt','.yml','.json','.html','.js','.sha256'):add(p)
    for p in ('base/oj.zip','base/policy_lib.py','base/manifest.txt','base/freeze.py','base/verify.py'):add(R/p)
    tree(R/'base/arena')
    for p in ['bridge/release','shortcuts/release','multi/standalone','rooms/release','rooms/supper','newself/release','unseen/release','unseen/next25/final25','unseen/next25/duplex']:
        tree(R/p,omit=('split24','vault24','relay24','tmp','cache'))
    tree(R/'unseen/next25',False,ext=('.py','.md'))
    tree(R/'team/release',False)
    for p in ('lib','final24','double/trial2'):tree(D/p)
    src='''lab24 allow24 auditfinal24 publish24 checkpartners24 rebuild24 redo24 design24 design24_pre hold24 dawn24 score24 dawnscore24 dawnbench24 assay24 scratchbench24
    packfinal24 routetest25 dump25 beacon24 option25 bridgepg24 rack24 exit24 turn24 road24 river24 spare24 tracker24 sense24 decide24 identify24 respond24
    evidence24 pilot24 likelihood24 tray24 flight24 router24 roam24 specialist24
    fittrace24 fitstyle24 fitidentify24 fitlive24 fitprofile24 fitbayes24 learnbeacon24 traceexpand24 traces24 arena24 devrivals24 rivals24
    trainrole24 trainfitted24 trainweir24 trainreact24 trainclub24 trainfuse24 traincrew24 trainfinish24 trainlead24 trainstick24 trainsteady24 trainrush24
    study24 profilepool24 frontier24 events24 chore24 sides24 assemble324 rule24 run24 watch24 lead24 train24 crewbench24'''
    for root in src.split():
        p=D/(root+'.py')
        if p.is_file():add(p)
    for p in D.glob('*.npz'):add(p)
    for p in ('holdout-design','iota','orchid','plum','tulip','sense24','evidence24','profile24','identify24','beacon24'):add(D/(p+'.json'))
    for p in ('cooks25.json','cooks25.npz'):add(D/'nets'/p)
    for p in D.glob('*'):
        if p.suffix in ('.cpp','.h','.hpp'):add(p)
    for p in ('sides.cpp','world2.hpp'):add(D/'squad'/p)
    for p in ('active','macro'):tree(D/p,False,ext=('.py','.h','.hpp','.cpp','.json'))
    for name,epochs in [('cross',(500,950)),('piers',(800,)),('market',(600,))]:
        d=D/'macro'/name
        add(d/'current.json')
        for epoch in epochs:add(d/f'net{epoch}.npz')
        meta=read(d/'current.json')
        for m in meta['teachers']:
            for p in train25.pool(int(m),meta['config']['kind']):add(p)
    for m,g in read(D/'iota.json').items():
        for idx,tag in g.items():
            z,sep,x=tag.partition(':')
            for f in (D/'react').glob(f'{z}_{m}_{x or idx}.*'):
                if f.suffix in ('.bin','.src','.nn','.pg','.log','.json'):add(f)
    for v,p in [(23,'build/lab23.py'),(9,'build/lab9.py'),(12,'build/drift12/fixed.py'),(12,'build/drift12/adjust.py'),(12,'build/drift12/probe.py'),
                (6,'src/evaluate.py'),(6,'src/neural_partner.py'),(6,'src/policy_lib.py'),(6,'src/core.py'),(6,'src/cross.py'),(6,'src/dynamics.py'),
                (6,'src/cold.py'),(6,'build/runtime6/check.py'),(6,'build/zoo6/partner6.py'),(6,'build/zoo6/train6.py')]:
        add(chain[v]/p)
    for v in [6,9]:tree(chain[v]/'src/arena')
    for p in ('core.py','cross.py','dynamics.py','policy_lib.py'):add(chain[9]/'src'/p)
    for j in range(6,11):
        for p in (D/'validation'/f'trial{j}').glob('rl*'):
            if p.suffix in ('.npz','.json'):add(p)
    for m in range(20):
        if m in (2,8,16,17):continue
        p=D/'active'/('wide'if m<10 else 'terrain')/f'peer_{m}_5'
        add(p/'current.json');add(p/('net200.npz'if m<10 else'net144.npz'))
    for p in (R/'logs').glob('*.json'):
        if p.stem in ('integration','anchor','archive-check','isolated','final-summary','development')or any(
            p.stem in ('base-'+s,'src-'+s,'comparison-src-'+s) for s in SUITES):add(p)
    return docs
def pack(path):
    docs=define()
    x=Counter()
    for k,p in docs.items():x[k.split('/')[0]]+=p.stat().st_size
    print('files',len(docs),'MiB',[(k,round(s/1048576,2))for k,s in x.most_common(14)],flush=True)
    tmp=path.with_suffix('.part')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=3)as z:
        for name,p in sorted(docs.items()):
            method=ZIP_STORED if p.suffix in ('.npz','.zip','.xz','.gz')else ZIP_DEFLATED
            z.write(p,name,compress_type=method)
    tmp.replace(path)
    print('package',path.stat().st_size,sha(path),flush=True)
def check(path,full,save_result=True):
    sx=time.monotonic()
    with tempfile.TemporaryDirectory(dir=R/'temp')as tmp:
        folder=Path(tmp)
        with ZipFile(path)as z:
            assert not z.testzip()
            z.extractall(tmp)
        for args in [('build/rebuild24.py',),('build/redo24.py',),('build/rebuild24.py','audit' if full else 'inputs')]:
            subprocess.run([sys.executable,'-B','-E',*args],cwd=tmp,check=True)
        assert sha(folder/'oj.zip')==FINAL
        if full:
            subprocess.run([sys.executable,'-B','-E','build/checkpartners24.py'],cwd=tmp,check=True)
            subprocess.run([sys.executable,'-B','-E','build/publish24.py'],cwd=tmp,check=True)
            assert read(folder/'logs/final-summary.json')==read(R/'logs/final-summary.json')
            assert (folder/'README.md').read_bytes()==(R/'README.md').read_bytes()
        if save_result:
            save(R/'logs'/('delivery-check.json' if full else 'rebuild-check.json'),dict(archive=FINAL,package=sha(path),expanded_test=True,score_tables=full,partner_startup=500 if full else 0,bytes=path.stat().st_size,seconds=round(time.monotonic()-sx,2)))
    print('verified',sha(path),flush=True)
if __name__=='__main__':
    from allow24 import guard
    guard(2700)
    final='final'in sys.argv
    path=R/'reproduction.zip' if final else R/'temp/bundle-preliminary.zip'
    if 'list'in sys.argv:
        docs=define();print('files',len(docs),sum(x.stat().st_size for x in docs.values()))
    else:
        if 'check'not in sys.argv:pack(path)
        check(path,final)
        if final:
            assert sha(R/'oj.zip')==FINAL and sha(R/'base/oj.zip')==ANCHOR
            files=['oj.zip','base/oj.zip','reproduction.zip','README.md','REPRODUCE.md','logs/final-summary.json','logs/delivery-check.json']
            (R/'SHA256SUMS.txt').write_text(''.join(sha(R/f)+'  '+f+'\n' for f in files),encoding='utf8',newline='\n')
