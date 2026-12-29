"""Reproducible trainer and evaluation helpers. Only the V22-S release is the parent."""
import os,sys,importlib.util,time,json,hashlib,zipfile,random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
D=Path(__file__).resolve().parent
R=D.parent
P=R.parent
V23=P/'lab4-v23' if not (R/'v23').is_dir() else R/'v23'
sys.path.insert(0,str(V23/'build'))
import lab23 as legacy
V=legacy.V
P22=legacy.P22
Z=legacy.Z
FAMILIES=legacy.FAMILIES
generate=legacy.generate
sys.path[:0]=[str(D),str(R/'base'),str(legacy.P12/'build/drift12')]
import numpy as np
ANCHOR="7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049"
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,default=int),encoding='utf8')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def freeze(src):
    p=src/'oj.zip' if src.name=='base' else src.parent/'oj.zip'
    with zipfile.ZipFile(p)as z:
        assert all((src/k).read_bytes()==z.read(k) for k in z.namelist())
    sig=sha(p)
    if src.name=='base':assert sig==ANCHOR
    return sig
def public():return [dict(m,split='public')for m in read(R/'public-maps.json')]
def pgroot(t):
    a,b=map(int,t.split('_'));v={23:V23,22:P22,21:legacy.P21,20:legacy.P20,19:legacy.P19,18:legacy.P18,17:legacy.P17,16:legacy.P16,13:legacy.P13,12:legacy.P12,24:R}[a]
    p=v/'build'/('drift12' if a==12 else 'validation')
    return p/('trial'+str(b)) if b else p
def localpeer(name):
    if name in ('jade','lake','ocean'):
        import finaltrain23 as l
        return l.peer(name)
    return legacy.peer(name)
def opponent(name,m,seeds,i):
    if name[:2]in ('pg','id'):
        import fixed
        fixed.D=pgroot(name[2:])
        return fixed.Fixed('adjusted'if name[:2]=='pg'else 'fixed',m,seeds,i)
    b=localpeer(name)
    b.reset(seeds,i)
    return b
def pgfiles(m):
    out=[]
    for v in (23,22,20,19,18,17,16,13,12):
        for g in (0,1,2,3,4,5,6):
            p=f'{v}_{g}'
            if (pgroot(p)/f'rl{m}.npz').is_file():out.append('pg'+p)
    return out
def table(m):
    # split several random initialization groups. A second, disjoint validation suite is built after model selection.
    p=pgfiles(m)
    return dict(rule=['balanced','delivery','patient'],
       bc=['amber','opal','slate','jade','lake','ocean','steel','lilac','fjord','jasper','olive','pine'],
       pg=p[:6]+p[7::4][:4])

