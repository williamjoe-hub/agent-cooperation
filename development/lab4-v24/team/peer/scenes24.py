"""Reproducible unseen-geometry BC and policy-gradient auxiliaries (offline only)."""
import os,sys,time,gc,json,hashlib,pickle,zlib
from pathlib import Path
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
D=Path(__file__).resolve().parent
P=D.parents[1]
R=P.parent
S=P/'base'
CSV=D/'data'
CSV.mkdir(exist_ok=True)
A=D/'actors'
A.mkdir(exist_ok=True)
sys.path[:0]=[str(S),str(R/'lab4-v22/build'),str(R/'lab4-v12/build/drift12')]
import lab22
sys.path[:0]=[str(S),str(R/'lab4-v12/build/drift12')]
import fixed,adjust
from arena.maps import generate
from dynamics import initial,decode,step,encode
from core import kitchen
from work13 import area
from submission import Agent,Episode
assert Path(sys.modules['submission'].__file__).parent==S
assert hashlib.sha256((S/'oj.zip').read_bytes()).hexdigest()=='7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049'
FAMS=('multiroom','bottleneck','ring','multiroom','bottleneck','open')
def make(j):
    if j>=90:
        examples=json.loads((D/'alley-layouts.json').read_bytes())
        return examples['maps'][j-90]
    return generate(FAMS[j%6],9553187+1277*j)
def layouts():
    extra=D/'alley-layouts.json'
    total=90+len(json.loads(extra.read_bytes())['maps']) if extra.exists() else 90
    return [make(j) for j in range(total)]
def clear():
    mods=list(sys.modules.values())
    for m in mods:
        if m is None or not getattr(m,'__file__',None) or Path(m.__file__).parent!=S: continue
        for f in list(vars(m).values()):
            if hasattr(f,'cache_clear'):f.cache_clear()
    gc.collect()
fixed.maps=adjust.maps=layouts
fixed.D=adjust.D=A
fixed.enter=adjust.enter=lambda v: None
def train(j):
    fixed.W=(64,80,64,80,96,72)[(j//2+j%5)%6]
    fixed.N=19+(j*7)%12
    fixed.EPOCHS=18+(j*3)%8
    adjust.N=12+(j*3)%7
    adjust.UPDATES=8+(j*5)%6
    if not (A/f'map{j}.json').exists():fixed.train(j,903339)
    if not (A/f'rl{j}.json').exists():adjust.fit(j,140234)
    clear()
def peer(j,name,seeds,i):
    if name in ('fixed','adjusted','decisive','broad'):
        return fixed.Fixed(name,j,seeds,i).act_batch
    a=lab22.peer(name)
    a.reset(seeds,i)
    return a.act_batch
if __name__=='__main__':
    for j in range(*map(int,sys.argv[1:])):train(j)

