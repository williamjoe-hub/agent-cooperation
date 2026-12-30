"""Compare primitive geometry, masks and observable histories on identical CPU traces."""
from sextantscore30 import *
from sextant30 import Rider
from pair30 import sources
from dynamics import step
import atlasmake30 as atlas
def frames(m,n):
    if m>=10:
        f=atlas.DIR/f'{m}.npz'
        with np.load(f)as z:
            poses=np.ascontiguousarray(np.c_[z['pair'][:n],z['config'][:n,0]],'i')
            moves=np.ascontiguousarray(z['data'][:n,:,:2],'i')
        return atlas.nc.terrain(m),poses,moves
    f=next(q for q in sources('chalk','dory',m).glob(f'{m}-*.npz')if read(q.with_suffix('.json'))['group']=='ppo')
    with np.load(f)as z:hist=z['tr']
    ys=hist[:,:n//2].reshape(-1,400,24)
    return public()[m],np.ascontiguousarray(np.c_[ys[:,0,:2],np.repeat([0,1],n//2)],'i'),np.ascontiguousarray(ys[:,:,6:8],'i')
def check(m,n):
    spec,pos,moves=frames(m,n)
    k,objects,geo=layout(spec);n=len(pos)
    X=np.empty((n,400,1024),'f');H=np.empty((n,400,16),'f')
    assert not host().local30(geo.ctypes.data,n,pos.ctypes.data,moves.ctypes.data,X.ctypes.data,H.ctypes.data,None,None)
    begin=time.perf_counter()
    for idx,(a,b,i) in enumerate(pos.tolist()):
        z=(*((b,a)if i else (a,b)),1,1,(23,23),())
        actor=Rider(k,i)
        for t,(u,w)in enumerate(moves[idx].tolist()):
            actor.observe(z,t);x,h=actor.fields()
            for name,y,g in [('X',x,X[idx,t]),('H',h,H[idx,t])]:
                if np.max(np.abs(y-g))>2.e-6 or not np.isfinite(g).all():
                    print('diff',name,idx,t,z,[(int(i),float(y[i]),float(g[i]))for i in np.flatnonzero(np.abs(y-g)>2.e-6)[:10]])
                    raise ValueError('mismatch')
            actor.last=u
            z=step(k,z,*((w,u)if i else(u,w)))[0]
    print('sextant',m,'checked',n*400,'frames',round(time.perf_counter()-begin,2),flush=True)
if __name__=='__main__':
    for m in sys.argv[1:]:check(int(m),4)
