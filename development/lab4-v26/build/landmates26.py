"""Independent partner collection for connected layouts. The three groups share neither geometry nor policy parameters."""
from relaymates import *
FAMS=[0,1,2,4]
def world(j):
    b,f=divmod(j,4)
    return 450+5*b+FAMS[(f+b)%4]
def peer(j):
    n=(j*7+j//4*5)%12
    return 10+n if j<64 else 36+n if j<96 else 48+n
def path26(j,t):
    return D/'partners'/f'peer_{world(j)}_{peer(j)}'/f'net{t}.npz'
def create(j,g):
    assert 0<=j<128
    args=argparse.Namespace(n=(16,20,18,16)[j%4],epochs=3,lr=(.00131,.0017,.00121,.00151)[(j//4+j)%4],
        pretrain=(12,18,15,13,16)[j%5],steps=96,width=(48,64,64,56)[j%4],guard=g)
    work(world(j),peer(j),args)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('start',type=int);q.add_argument('last',type=int);q.add_argument('step',type=int);q.add_argument('--guard',type=int,default=5080);a=q.parse_args()
    for j in range(a.start,a.last,a.step):create(j,a.guard)

