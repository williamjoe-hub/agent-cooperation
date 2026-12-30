"""Verify Python inference from independent observations at every timestep."""
from choirscore30 import *
from choir30 import Pilot
from dynamics import step
from wharffit30 import roster
import atlasmake30 as charts
import spot29 as dev
def run(m,n,name,tick):
    spec=public()[m] if m<10 else charts.nc.terrain(m)
    k,board,geo=layout(spec)
    geo=road.encode(k,mix.local(k,geo))
    rng=np.random.default_rng(9360116+m)
    if m<10:files=[locate(m,key)for key in roster(m,'pure')[:5]]
    else:
        from regattamap30 import catalogue
        scope=argparse.Namespace(extra=104,families=[0,2,4])
        files=catalogue(scope)[m][:5]
    dll=host()
    assert dll.prepare24(1,k.w,len(board),board.ctypes.data,None,0)==2
    dll.setup25()
    w=tr.joined(tr.pad(f,len(board))for f in files)
    dll.bank24(len(files),w.ctypes.data)
    raw=model_read(HOME/'nets'/name/f'net{tick}.npz')
    params=tuple(model_split(raw).values())
    meta=np.ascontiguousarray(np.stack((np.arange(n)%2,np.arange(n)%len(files),rng.choice([0,9,21,47],size=n)),axis=1),dtype='i2')
    meta[:,2]=0
    orig=np.zeros((n,400,24),'i2');orig[:,0,2:4]=1;orig[:,0,4:6]=23
    orig[:,0,:2]=seats(k)[rng.integers(0,len(seats(k)),n)]+rng.integers(0,4,(n,2))
    noise=rng.random((n,400),dtype='f')
    view=np.zeros((n,400,5),'i2');res=np.zeros((n,6),'i2')
    assert dll.replay30(geo.ctypes.data,n,meta.ctypes.data,noise.ctypes.data,orig.ctypes.data,raw.ctypes.data,res.ctypes.data,-1,1,view.ctypes.data)==0
    notes=[];wall=0.;made=0
    for j in range(n):
        p,q=orig[j,0,:2].tolist();i=int(meta[j,0])
        z=(*((q,p)if i else(p,q)),1,1,(23,23),())
        actor=Pilot(k,i)
        for t in range(400):
            st=time.perf_counter()
            actor.observe(z,t);choice=actor.macro(params,1)
            wall+=time.perf_counter()-st
            a,b=view[j,t,:2].tolist()
            if choice!=a:notes.append((j,t,a,b,choice))
            actor.last=a
            z,r=step(k,z,*((b,a)if i else(a,b)));made+=r
    print(m,name,tick,'diff',len(notes),'of',400*n,'orders',made,'seconds',round(wall,2),'example',notes[:2],flush=True)
    assert made==res[:,0].sum()and len(notes)<max(2,n//2)
if __name__=='__main__':
    budget(2340)
    for m in sys.argv[4:]:run(int(m),int(sys.argv[3]),sys.argv[1],int(sys.argv[2]))

