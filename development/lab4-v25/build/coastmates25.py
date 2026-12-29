"""Bank of independent agents for procedural kitchens, separate from benchmark pools."""
from lab25 import *
from relaymates import terrain
import subprocess
RANGES={'train':range(0,24),'development':range(24,32),'audit':range(32,42),'other':range(42,58)}
def make(m):
    return 43+5*m
def policy(j):
    return 80+(j*7+3)%12
def plan(j):
    return dict(m=make(j),v=policy(j),width=64,steps=64 if j<24 else 96,
                pretrain=(11,16,9,18)[j%4],n=20 if j<24 else 24,epochs=3,lr=(.0019,.00145,.00165)[j%3])
def file(j,e):
    return D/'partners'/f'peer_{make(j)}_{policy(j)}'/f'net{e}.npz'
def tasks(sub,mod):
    order=list(RANGES['train'])+list(RANGES['development'])+list(RANGES['audit'])
    for j in order[sub::mod]:
        params=plan(j);m=make(j);v=policy(j)
        f=D/'partners'/f'peer_{m}_{v}'
        guard(3100+j%2*240)
        cmd=[sys.executable,'-B','-E',str(D/'relaymates.py'),str(v),str(m),'--guard','2690']
        for k,w in params.items():
            if k not in ('m','v'):cmd+=['--'+k,str(w)]
        with open(D/f'water{j}.log','a')as g:subprocess.run(cmd,stdout=g,stderr=g,check=True)
        doc=read(f/'done.json')
        assert doc['spec']==terrain(m) and doc['checkpoints'][str(params['steps'])]==sha(file(j,params['steps']))
        print('collected',j,flush=True)
if __name__=='__main__':
    tasks(int(sys.argv[1]),int(sys.argv[2]))
