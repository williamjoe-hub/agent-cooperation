"""Local-only tools for the next frozen release. No use of evaluator information."""
from pathlib import Path
import time,sys,hashlib,math,json,os,zipfile,random,functools,importlib
from collections import Counter,defaultdict
for k in 'OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS'.split():os.environ[k]='1'
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent
P=R.parent
L=P/'lab4-v24'
V=L/'build'
A=D/'coach'
B=R/'base'
SH=D/'shared'
sys.path[:0]=[str(D),str(SH),str(A)]
sys.path.append(str(B))
ANCHOR='f048c3d69c3196b340e9fc383ff8e0b19967b047c8074b348ee1e7763a23b357'
from arena.maps import generate,FAMILIES
from allow24 import guard,available
def read(p):return json.loads(Path(p).read_bytes())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,default=int),encoding='utf8')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def public():return [dict(row,split='public')for row in read(R/'public-maps.json')]
def archive(src):
    f=src/'oj.zip'if src==B else src.parent/'oj.zip'
    sig=sha(f)
    if src==B:assert sig==ANCHOR
    with zipfile.ZipFile(f)as z:
        assert all((src/p).read_bytes()==z.read(p)for p in z.namelist())
    return sig
def opponents(peer,seed,i):
    from policy_lib import greedy
    class Rule:
        def __init__(self):
            self.rng=[np.random.default_rng(x) for x in seed]
        def act_batch(self,obs):
            return [greedy(o,i,g,peer)for o,g in zip(obs,self.rng)]
    return Rule()
def opponent(peer,m,seed,i):return opponents(peer,seed,i)
if __name__=='__main__':
    assert archive(B)==ANCHOR
    score=dict(score=12.560,ci=[12.536,12.585],self=15.071,cross=11.301,transfer=11.937)
    assert abs((score['self']*2+3*score['cross']+score['transfer']*2)/7-score['score'])<.001
    with zipfile.ZipFile(B/'oj.zip')as f:
        files={s:sha(B/s) for s in f.namelist()}
    save(R/'logs/origin.json',dict(archive=ANCHOR,label='V24-R',oj=score,source='user-reported, assumed latest released package',files=files,goal=13.038))
    print(len(files),ANCHOR)
