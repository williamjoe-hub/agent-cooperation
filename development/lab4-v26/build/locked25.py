"""Construct independent population and map folds before running final tests."""
from lab25 import *
from relaymates import terrain
from bench25 import file,RULES
import argparse
SCHEDULE={
  'opal':dict(t=410,seed=2018939,agents=[70]),
  'harbor':dict(t=10,seed=973401,agents=[64]),
  'saffron':dict(t=20,seed=1213724,agents=[65,66]),
  'cedar':dict(t=30,seed=1792719,agents=[67]),
}
PLAN={
 70:dict(width=96,n=32,pretrain=5,steps=224,epochs=3,lr=.00155),
 64:dict(width=64,n=24,pretrain=16,steps=96,epochs=3,lr=.00172),
 65:dict(width=80,n=24,pretrain=24,steps=160,epochs=3,lr=.00143),
 66:dict(width=96,n=32,pretrain=32,steps=0,epochs=3,lr=.00153),
 67:dict(width=64,n=32,pretrain=10,steps=128,epochs=4,lr=.00198),
}
def ident(name,idx):
    n=SCHEDULE[name]['t']
    return idx if idx<10 else n+((idx-10)//2)+(idx%2)*5
def label(v):return f"live{v}-{PLAN[v]['steps']}"
def games(name,i):
    def rule(l=0):return RULES[(i+l)%3]
    if name=='opal':
        return (rule(2),rule(1),label(70))if i<10 else(rule(2),label(70))
    if name=='harbor':
        return (rule(),rule(1),label(64))if i<10 else(rule(1),label(64))
    if name=='saffron':
        return (rule(2),label(66),label(65))if i<10 else (label(66),label(65))
    if name=='cedar':
        return (rule(1),('plum','tulip','orchid')[(i+2)%3],label(67))if i<10 else(rule(),label(67))
    raise ValueError(name)
def fold(name):
    d=SCHEDULE[name]
    spec=[terrain(ident(name,i))for i in range(20)]
    assert len({tuple(s['grid'])for s in spec})==20
    return dict(name=name,ids=[ident(name,i)for i in range(20)],partners=[list(games(name,i))for i in range(20)],maps=spec,
                seed=d['seed'],training={str(v):PLAN[v]for v in d['agents']},source=sha(D/'relaymates.py'))
def lock():
    grids=set()
    for name in SCHEDULE:
        path=R/'logs'/f'{name}-locked.json'
        spec=fold(name)
        for s in spec['maps'][10:]:
            assert tuple(s['grid'])not in grids
            grids.add(tuple(s['grid']))
        if path.exists():assert read(path)==spec
        else:save(path,spec)
        print(name,sha(path))
def train(v,guardm,segment,count):
    import subprocess
    name=next(n for n,d in SCHEDULE.items()if v in d['agents'])
    spec=fold(name);assert spec==read(R/'logs'/f'{name}-locked.json')
    h=spec['ids'][segment::count]
    for m in h:
        guard(guardm)
        p=D/'partners'/f'peer_{m}_{v}'
        cmd=[sys.executable,'-B','-E',str(D/'relaymates.py'),str(v),str(m),'--guard',str(guardm)]
        for k,a in PLAN[v].items():cmd+=['--'+k,str(a)]
        with open(D/f'locked{v}_{m}.log','a')as g:subprocess.run(cmd,stdout=g,stderr=g,check=True)
        d=read(p/'done.json')
        assert d['checkpoints'][str(PLAN[v]['steps'])]==sha(file(m,label(v)))and d['spec']==terrain(m)
        print('created',name,v,m,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('v',type=int,nargs='?');ap.add_argument('--guard',default=3500,type=int)
    ap.add_argument('--offset',default=0,type=int);ap.add_argument('--count',default=1,type=int)
    args=ap.parse_args()
    if args.v:train(args.v,args.guard,args.offset,args.count)
    else:lock()
