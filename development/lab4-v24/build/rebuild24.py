"""Rebuild the exact frozen submission from the original verified archive, trained tables and actor checkpoints."""
from pathlib import Path
import argparse,sys,subprocess,hashlib,zipfile,json,os
D=Path(__file__).resolve().parent
R=D.parent
ORIGIN='7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049'
TARGET='f048c3d69c3196b340e9fc383ff8e0b19967b047c8074b348ee1e7763a23b357'
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def restore():
    assert __debug__, 'Use Python without -O'
    assert sha(R/'base/oj.zip')==ORIGIN
    (R/'temp').mkdir(exist_ok=True)
    with zipfile.ZipFile(R/'base/oj.zip')as z:
        for n in z.namelist():
            assert n==Path(n).name and n not in ('.','..')
            p=R/'base'/n
            if not p.exists():p.write_bytes(z.read(n))
            else:assert p.read_bytes()==z.read(n),p
    (R/'logs').mkdir(exist_ok=True)
    print('Input verified',ORIGIN,flush=True)
def execute(*args):
    subprocess.run([sys.executable,'-B','-E',*map(str,args)],check=True,cwd=R)
def rebuild():
    restore()
    if (R/'oj.zip').exists():
        assert sha(R/'oj.zip')==TARGET,'A different archive already exists here. Use a clean extraction.'
    if (R/'src').is_dir() and not (R/'oj.zip').exists() and (R/'src/submission.py').exists():
        raise ValueError('Use a clean extracted directory.')
    execute('build/dump25.py','cooks25','cross:500','market:600','piers:800')
    execute('build/packfinal24.py','.','--mix','iota')
    assert sha(R/'oj.zip')==TARGET
    execute('build/auditfinal24.py','archive')
    print('Rebuilt',TARGET,flush=True)
def score():
    execute('build/score24.py','src','flight','mirror','mixed','learn')
    execute('build/dawnscore24.py','src','dawn')
def run():
    p=argparse.ArgumentParser()
    p.add_argument('action',nargs='?',default='rebuild',choices=['rebuild','audit','replay','inputs','score'])
    a=p.parse_args()
    if a.action=='rebuild':rebuild()
    elif a.action=='audit':
        execute('build/auditfinal24.py','archive')
        score()
    elif a.action=='score':score()
    elif a.action=='inputs':restore()
    else:
        execute('build/assay24.py','src','flight','mirror','mixed','learn','--workers','1','--tag','src')
        execute('build/dawnbench24.py','src','dawn','--workers','1','--tag','src')
        score()
if __name__=='__main__':run()
