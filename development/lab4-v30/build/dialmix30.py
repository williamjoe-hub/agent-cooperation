"""Six persistent specialisations, selected only from within-episode observations."""
from setup30 import *
STYLES=('adaptive','prep','service','independent','yield','relay')
def extend(parser):
    for k,v in dict(contract=.198,floor=.035,metaevery=6,metafrac=.21).items():
        parser.add_argument('--'+k,default=v,type=type(v))
def imprint(style):
    q=np.zeros(32,'f')
    if style:q[style-1:30:5]=1.375
    return q
def folded(w,style):
    # Exact affine substitution up to floating-point summation order.
    z={k:w[k].copy()for k in 'AaBbCc'}
    z['a']+=imprint(style)@z['A'][1632:]
    z['A'][1632:]=0.
    return z
def compress(x):
    return np.rint(np.clip(np.concatenate([x[:,:640],x[:,1408:1632]],axis=1),-3.96,3.96)*32).astype('i1')
class Basket:
    def __init__(self,cfg,out):
        self.cfg=cfg;self.cache=[];self.out=out
        self.ratio=cfg.contract
        self.f=cfg.metaevery
        self.begin=int(cfg.steps*cfg.metafrac)
        self.summary=[];self.hashes={}
        assert cfg.n%6==0 and cfg.n%cfg.copies==0
    def measure(self,j):
        return self.f and j>self.begin and j%self.f==1%self.f and j%self.cfg.save and j!=self.cfg.steps
    def pair(self,sample,paired,copies,rng,gate):
        n=len(sample);k=n//copies
        assert np.all(sample[:,:5]==np.repeat(sample[::copies,:5],copies,axis=0))
        t=int(rng.choice([14,18,21,25,30,36,44,54,65,76,92,105,133,180,240] if gate else
           [0,0,0,0,0,5,12,14,21,25,31,40,45,60,80,110]))
        if paired:
            # Every counterfactual sibling has the *same* preferences here.
            # A new role assignment must not invalidate paired action scores.
            role=rng.integers(0,6,k)
            sample[:,5]=np.repeat(role,copies)
            return -1
        sample[:,5]=np.tile(np.arange(6),k)+8*t
        return t
    def credit(self,j,out,t):
        # Decay the encouragement while maintaining an unshaped neutral lane.
        fr=j/self.cfg.steps
        self.ratio=max(self.cfg.floor,self.cfg.contract*(1.-fr)**.68)
        out[t:,:,3]+=out[t:,:,12]*self.ratio
    def observe(self,j,t,net,out,sample,m):
        n=len(sample)
        import cuda30 as gpu
        raw=np.empty((n,1664),'f')
        gpu.check(gpu.lib.cuMemcpyDtoH_v2(gpu.P(raw.ctypes.data),net.feed.offset(n*1664*4*t),gpu.S(raw.nbytes)))
        assert np.isfinite(raw).all()
        q=raw.reshape(-1,6,1664)
        assert np.abs(q[:,:,:1632]-q[:,:1,:1632]).max()<.0001
        for i in range(6):
            assert np.array_equal(q[0,i,1632:],imprint(i)),q[0,i,1632:]
        # No feature below is obtained before the prefix is actually observed.
        x=compress(raw[::6])
        points=out[t:,:,4].sum(0).reshape(-1,6).astype('i2')
        flow=out[t:,:,4].cumsum(0).mean(0).reshape(-1,6).astype('f')
        contacts=out[t:,:,7].sum(0).reshape(-1,6).astype('i2')
        spec=np.array([[j,m,t,*map(int,p[:4])]for p in sample[::6]],'i')
        self.cache.append((spec,x,points,flow,contacts))
        if len(self.cache)>=96:self.flush()
    def flush(self):
        if not self.cache:return
        spec,x,points,flow,contacts=[np.vstack(rows)for rows in zip(*self.cache)]
        self.cache=[]
        f=self.out/f'roles{spec[-1,0]}.npz'
        np.savez_compressed(f,id=spec,x=x,y=points,time=flow,jam=contacts)
        self.hashes[f.name]=sha(f)
        rel=points-points[:,:1]
        stats=dict(n=len(x),at=int(spec[-1,0]),avg=points.mean(0).tolist(),best=float(rel.max(1).mean()),
            choose=np.bincount(points.argmax(1),minlength=6).tolist(),varied=int((np.ptp(points,axis=1)>0).sum()))
        self.summary.append(stats)
        save(self.out/'specialists.json',dict(samples=self.hashes,report=self.summary))
        print(self.cfg.name,'gate',spec[-1,0],'samples',len(x),'d',np.round(rel.mean(0),3),'envelope',round(stats['best'],3),'changed',stats['varied'],flush=True)

