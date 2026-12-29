"""A vectorized training environment. Isolated per process, never used during submission."""
from pathlib import Path
import os,sys,ctypes as c
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from lab25 import *
from core import kitchen
from dynamics import encode,decode,step,initial
from policy_lib import feature_tensor
def bind():
    lib=c.CDLL(str(HERE/('gym24.dll'if os.name=='nt'else'gym24.so')))
    P=c.c_void_p;I=c.c_int
    for name,types in [('reset24',[P]),('get24',[P]),('move24',[P,P]),('observe24',[I,P]),('prepare24',[I,I,I,P,P,I])]:
        f=getattr(lib,name);f.argtypes=types;f.restype=(c.c_int if name=='prepare24'else None)
    return lib
def features(grid):
    for c,v in enumerate(grid):
        for i in {1:(0,1,2,3,4,5,6,7,8,9,18,21,22,23),2:(11,18,21,22,23),8:(16,18,20,21)}.get(v,()):
            yield 26*c+i
    yield 25
class Gym:
    def __init__(self,spec,n=32,mask=None):
        self.n=n
        self.spec=spec
        obs=initial(spec,0);self.k=kitchen(obs)
        grid=np.asarray(obs['objects'],'i').ravel()
        self.grid=grid
        self.dim=len(grid)*26
        if mask is None:mask=list(features(grid))
        self.idx=idx=np.ascontiguousarray(mask,'i')
        self.f=len(idx)
        self.sc=np.where(idx%26==20,1/20,np.where((idx%26==16)|(idx%26==18),1/3,1.)).astype('f')
        self.lib=lib=bind()
        assert len(self.k.pots)<=2 and len(grid)<128 and 0<n<=1024
        assert lib.prepare24(n,self.k.w,len(grid),grid.ctypes.data,idx.ctypes.data,len(idx))==len(self.k.pots)
        self.x=np.zeros((n*2,len(idx)),'u1')
        self.e=np.empty((n,2,14),'u1')
    def reset(self,seed):
        raw=[initial(self.spec,seed+j) for j in range(self.n)]
        for o in raw[1::2]:o['players'].reverse()
        z=[encode(self.k,o)for o in raw]
        poses=np.ascontiguousarray([s[:2]for s in z],'i')
        self.lib.reset24(poses.ctypes.data)
        self.t=0
        return z
    def observe(self):
        self.lib.observe24(self.t,self.x.ctypes.data)
        return self.x
    def move(self,actions):
        a=np.ascontiguousarray(actions,'u1')
        assert a.size==self.n*2 and np.max(a)<=5
        self.lib.move24(a.ctypes.data,self.e.ctypes.data)
        self.t+=1
        return self.e
    def state(self):
        b=np.zeros((self.n,len(self.grid)+6),'i')
        self.lib.get24(b.ctypes.data)
        return [(*a[:4],tuple(a[4:4+len(self.k.pots)]),tuple((j,h)for j,h in enumerate(a[6:]) if h)) for a in b.tolist()]
def validate(m,n=10):
    g=Gym(public()[m],n)
    rng=np.random.default_rng(1187352+23*m);z=g.reset(18991213+100*m)
    partner=opponent("delivery",m,list(range(n)),0)
    other=opponent("patient",m,list(range(n)),1)
    total=0
    for t in range(400):
        x=g.observe()
        obs=[decode(g.k,u,t)for u in z]
        if t%13==0 or t>358:
            ref=np.asarray([feature_tensor(o,j).ravel()[g.idx]for o in obs for j in (0,1)])
            assert np.array_equal(x,ref),(m,t,np.argwhere(x!=ref)[:2])
        a=np.array([partner.act_batch(obs),other.act_batch(obs)]).T.copy()
        p=rng.random(a.shape)
        w=p<np.linspace(0,.24,n)[:,None]
        a[w]=rng.integers(6,size=w.sum())
        r=g.move(a)[:,:,5].sum(axis=1)
        y,valid=zip(*(step(g.k,u,int(l),int(v))for (l,v),u in zip(a,z)))
        assert list(y)==g.state(),(m,t)
        assert np.array_equal(valid,r),(m,t)
        z=y;total+=int(r.sum())
    return total
if __name__=='__main__':
    values=[validate(m)for m in range(10)]
    save(HERE/'checked.json',dict(transitions=40000,files={n:sha(HERE/n)for n in ('gym24.py','gym24.cpp')},orders=values))
    print(values,flush=True)


