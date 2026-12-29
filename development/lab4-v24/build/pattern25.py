from lab24 import *
import argparse
from readstyle25 import Record
from dynamics import initial,encode,step
from core import kitchen
from allow24 import guard
fams=['rules','bc','warm','ppo']
ticks=[9,12,15,19,24,30,36,42,50,58,67,75,85,95,108,120,135,150,165,180,200,220,240,260,285,310,335,360,385,399]
def file(j,fam):
    return D/'frontier/runs/release-theta'/f'{j}_{fam}_{3 if fam in fams[:2]else 4}_1724003.json'
def data(j,g):
    p=file(j,fams[g])
    if not p.exists():return
    root=D/'features25';root.mkdir(exist_ok=True)
    f=root/p.with_suffix('.npz').name
    if f.is_file():return
    v=read(p)
    cfg=v['board']
    k=kitchen(initial(cfg,1));values=[]
    for i,scores in enumerate(v['orders']):
        for r,score in enumerate(scores):
            o=initial(cfg,v['seeds'][r])
            if r%2:o['players'].reverse()
            z=encode(k,o);w=Record();acc=0
            for t,u in enumerate(v['acts'][i]):
                w.watch(k,z,i)
                if t in ticks:values.append([j,g,i,r,t,*w.features()])
                a,b=divmod(ord(u[r])-65,6)
                w.last=a
                z,n=step(k,z,*((b,a)if i else(a,b)))
                acc+=n
            assert acc==score
    np.savez_compressed(f,x=np.asarray(values,'f'),source=sha(p),code=sha(D/'readstyle25.py'))
    print('features',j,fams[g],len(values),flush=True)
if __name__=='__main__':
    guard(1980)
    for j in list(range(24))+list(range(128,160)):
        for g in [0,1,2,3]:data(j,g)
