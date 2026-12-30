"""Independent out-of-sample confirmation on geometries set aside before training."""
from setup30 import *
from vbench30 import s
import islands30 as boards
import argparse
fallback=s.locator
hold=boards.rows('check')
assert len(hold)==72
mapping={q['m']:q for q in hold}
def locate(m,name):
    if name.startswith('w-'):
        assert m in mapping
        return boards.target(m)/('net'+name[2:]+'.npz')
    return fallback(m,name)
def roster(pool,r):
    assert pool=='islands'
    row=hold[r]
    m=row['m'];files=boards.peers(m)
    assert boards.terrain(m)['map_hash']==row['grid']
    assert read(boards.target(m)/'done.json')['split']=='check'
    assert len(files)==4
    files=sorted(files,key=lambda f:int(f.stem[3:]))
    names=['w-'+f.stem[3:]for f in files]
    return m,dict(ppo=names,bc=[s.BC[(r+3*(r//5))%len(s.BC)]],rule=[s.bench25.RULES[(r*5+r//3)%3]])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--families',nargs='+',type=int,default=[4,2])
    p.add_argument('--groups',nargs='+',default=['ppo','bc','rule'])
    p.add_argument('--maps',nargs='+',type=int)
    for name,v in dict(n=4,seed=78913595,guard=2650,mod=1,offset=0).items():p.add_argument('--'+name,default=v,type=int)
    a=p.parse_args()
    assert '+' not in a.tag
    confirm(a.tag)
    s.locator=locate;s.getroster=roster
    a.light=True;a.pool='islands';a.path='islands'
    a.family=None
    if not a.maps:a.maps=[r for r,q in enumerate(hold) if q['m']%5 in a.families]
    assert a.maps
    s.main(a)

