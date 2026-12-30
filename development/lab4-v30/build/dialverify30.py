"""Cross-check the GPU simulator against a separately executed local environment and actions."""
from lightscore30 import *
from dialgpu30 import Trainer
from dialmix30 import folded
from dialgpu30 import model_split
from wharffit30 import roster
def verify(m,name,tick,N):
    seat=public()[m]
    k,board,geo=layout(seat)
    names=roster(m,'pure')
    dll=host()
    tr.file=locate
    starts=tr.setup(dll,m,names)
    p=model_read(HOME/'nets'/name/f'net{tick}.npz')
    net=Trainer(N,4096,p)
    net.geo.set(mix.local(k,geo))
    net.peers.set(np.stack([encode_net(locate(m,u),board)for u in names]))
    z=config(N,starts,names,np.random.default_rng(771199),1,1.,1.)
    meta=np.ascontiguousarray(z[:,[0,3,5]],'i2')
    role=int(sys.argv[6])
    z[:,5]=role
    out,a,u=net.rollout(z,191914,True,debug=True)
    p=tr.joined(folded(model_split(p),role).values())
    draws=np.ascontiguousarray(u[:,:,1].T)
    orig=np.zeros((N,400,24),'i2');orig[:,0,:2]=z[:,1:3];orig[:,0,2:4]=1;orig[:,0,4:6]=23
    view=np.zeros((N,400,5),'i2')
    res=np.empty((N,6),'i2')
    status=dll.replay30(geo.ctypes.data,N,meta.ctypes.data,draws.ctypes.data,orig.ctypes.data,p.ctypes.data,res.ctypes.data,0,0,view.ctypes.data)
    assert status==0,status
    diff=a[:,:,6:8].transpose(1,0,2)!=view[:,:,:2]
    nbad=diff.any((1,2))
    who=[0,0]
    for j in np.flatnonzero(nbad):
        first=int(np.flatnonzero(diff[j].any(1))[0]);who[int(diff[j,first,1])]+=1
        if sum(who)<=4:print('first diff',j,first,a[first,j],view[j,first])
    print('equal',int((~nbad).sum()),N,'games; first deviations self/peer',who,'orders',float(out[:,:,4].sum(0).mean()),res[:,0].mean())
    assert nbad.sum()<=max(3,N//12)
    net.close()
if __name__=='__main__':budget(int(sys.argv[5]));verify(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
