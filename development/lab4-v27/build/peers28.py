"""Complete interrupted independent development teammates without overwriting frozen files."""
from lab27 import *
import mature27
ROOT28=ROOT.parent/'lab4-v28'
def stage(m,v):
    src=D27/'partners'/f'peer_{m}_{v}'
    old=read(src/'current.json')
    assert all(sha(src/f'net{i}.npz')==x for i,x in old['checkpoints'].items())
    if (src/'done.json').exists():return
    mature27.D27=ROOT28/'build'
    mature27.guard=lambda limit:guard(min(limit,3860))
    mature27.work(m,v)
    dst=mature27.D27/'partners'/src.name
    new=read(dst/'done.json')
    assert old['code']==new['code'] and old['config']==new['config']
    for j,h in old['checkpoints'].items():
        assert new['checkpoints'][j]==h,(m,v,j,h,new['checkpoints'][j])
    print('verified exact replay',m,v,len(old['checkpoints']),flush=True)
def file(m,n):
    import duel27
    if n.startswith('spar'):
        v,t=n[4:].split('-')
        p=ROOT28/'build'/'partners'/f'peer_{m}_{v}'/f'net{t}.npz'
        if p.exists():return p
    return duel27.source(m,n)
if __name__=='__main__':
    for k in sys.argv[1:]:stage(*map(int,k.split(':')))

