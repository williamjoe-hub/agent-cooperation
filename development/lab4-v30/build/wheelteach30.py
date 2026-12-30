"""Collect supervised warm starts using only the preset training population."""
from setup30 import *
from bench30 import s
from wharffit30 import roster
from oartrain30 import allowed,locate
import argparse
def run(args):
    group='ridertrain'
    m=args.m
    team=list(dict.fromkeys(roster(m,'pure')+roster(m,'mid')[::2]))
    assert all(allowed(m,key)and locate(m,key).exists()for key in team)
    s.getroster=lambda pool,r:(m,{'train':team})
    s.fallback=locate
    s.budget=lambda n:guard(args.reserve if n<args.guard else args.guard)
    s.main(argparse.Namespace(pool='public',tag='dory',n=args.n,guard=args.guard,maps=[m],offset=0,mod=1,groups=['train'],path=group,
                             seed=9471691+m*3888,light=False))
    root=HOME/'studies'/group/'dory'
    batch=[];seats=[];orders=[];config=[];files=[]
    for j,name in enumerate(team):
        f=root/(str(m)+'-'+name+'.npz')
        raw=read(f.with_suffix('.json'))
        with np.load(f)as data:slots=data['tr']
        count=slots.shape[1]
        for i in range(2):
            y=slots[i]
            seats.extend(y[:,0,:2]);orders.extend(raw['orders'][i]);config.extend([[i,j,0]]*count)
            batch.extend(y[:,:,[6,7,10,10]])
        files.append(f)
    dst=HOME/'teaching'/f'wheel_{m}.npz'
    np.savez_compressed(dst,pair=np.asarray(seats,'i'),data=np.asarray(batch,'u1'),orders=np.asarray(orders,'i2'),config=np.asarray(config,'i2'))
    save(dst.with_suffix('.json'),dict(m=m,map=public()[m]['map_hash'],peers=memo([locate(m,name)for name in team]),archive=sha(dst),code=sha(Path(__file__)),teacher=confirm('dory')['archive'],seeds=memo(files)))
    print(m,len(batch),'avg',round(float(np.mean(orders)),3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('--n',type=int,default=10);p.add_argument('--guard',type=int,default=2900);p.add_argument('--reserve',type=int,default=1630)
    run(p.parse_args())
