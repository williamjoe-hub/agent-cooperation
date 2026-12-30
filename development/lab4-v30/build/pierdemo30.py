"""Expert curriculum for the task selector. Trajectories use training peers exclusively."""
from pierboard30 import *
import oartrain30 as teacher
from wharffit30 import roster
import argparse
def trainlist(m):
    raw=teacher.pool(m,'even')
    bucket=list(dict.fromkeys(name for name in raw if allowed(m,name)and locate(m,name).is_file()))
    extended=roster(m,'pure')+roster(m,'mid')+roster(m,'soft')
    hard=[x for x in bucket if x not in extended]
    return list(dict.fromkeys(extended+hard))
def label(k,positions,moves):
    n=len(positions);trace=np.zeros((n,400,4),'u1');trace[:,:,:2]=moves
    shift=np.array([-k.w,k.w,1,-1])
    f=np.zeros((n,400),'i')
    p=np.zeros((max(k.moves)+1,6),'i')
    for j,r in k.moves.items():p[j]=r
    s,q=positions.T.copy()
    for t in range(400):
        x,y=moves[:,t].T
        f[:,t]=np.where(x==5,s//4+shift[s%4],255)
        a=p[s,x];b=p[q,y];hit=(a//4==b//4)|((a//4==q//4)&(b//4==s//4))
        s=np.where(hit,s//4*4+a%4,a)
        q=np.where(hit,q//4*4+b%4,b)
    last=np.full(n,255,'i');steps=np.full(n,100,'i')
    for t in range(399,-1,-1):
        active=f[:,t]!=255
        last[active]=f[active,t]
        steps+=1;steps[active]=1
        trace[:,t,2]=last;trace[:,t,3]=np.minimum(255,steps)
    return trace
def demo(m,seed,n):
    budget(2800)
    specs=public()[m];k,board,geo=layout(specs)
    names=trainlist(m)
    origin=BUILD/'nets'/('lock/net5600.npz'if m==9 else 'channel/net6200.npz')
    if not origin.is_file():origin=teacher.pretrained(m)
    rng=np.random.default_rng(seed)
    dll,starts=teacher.load(m,names)
    dll.replay29.argtypes=[c.c_int]+[c.c_void_p]*6+[c.c_int];dll.replay29.restype=c.c_int
    weights=tr.joined(teacher.get_net(origin,m))
    p=np.arange(n)%2
    config=np.zeros((n,3),'i2');config[:,0]=p
    config[:,1]=rng.integers(0,len(names),n)
    selected=rng.random(n)<.52
    config[selected,1]=rng.integers(0,min(26,len(names)),int(selected.sum()))
    trace=np.zeros((384,400,24),'i2');trace[:,0,2:6]=[1,1,23,23]
    seats0=starts[rng.integers(0,len(starts),n)];seats0[p==1]=seats0[p==1,::-1]
    results=np.empty((n,6),'i2');arr=np.zeros((n,400,4),'i2')
    for j in range(0,n,384):
        num=min(n-j,384)
        trace[:num,0,:2]=seats0[j:j+num]
        draws=rng.random((num,400),dtype='f')
        status=dll.replay29(num,config[j:].ctypes.data,draws.ctypes.data,trace.ctypes.data,weights.ctypes.data,
                  results[j:].ctypes.data,arr[j:].ctypes.data,int(m==9))
        assert status==0,status
        print('teacher',m,j+num,'avg',round(float(results[:j+num,0].mean()),3),flush=True)
    entry=label(k,seats0,arr[:,:,:2])
    dest=HOME/'teaching';dest.mkdir(exist_ok=True)
    f=dest/f'board{m}_{seed}.npz';assert not f.is_file()
    np.savez_compressed(f,pair=seats0,config=config,orders=results[:,0],data=entry)
    save(f.with_suffix('.json'),dict(m=m,seed=seed,n=n,source=memo([origin,Path(__file__),P/'pierboard30.py',P/('oarroom30.dll' if m==9 else 'oarhall30.dll')]),
           peers={name:sha(locate(m,name))for name in names},archive=sha(f)))
if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('m',type=int,nargs='+');args.add_argument('--seed',type=int,default=934725);args.add_argument('--n',type=int,default=4608)
    a=args.parse_args()
    for m in a.m:demo(m,a.seed,a.n)
