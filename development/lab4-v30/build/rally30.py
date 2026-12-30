"""Optimize real paired preferences, including choices outside the current actor's support."""
from setup30 import *
import mingle30 as mix
def ranked(out,span,copies,discount,bootstrap,scale=.135,switch=.012):
    time,n,_=out.shape
    count=time//span
    assert time==400 and n%copies==0 and count*span==400 and 2<=copies<=6
    data=out[::span]
    # Truncate the bootstrapped advantage so that a branch at a bad estimate
    # cannot outweigh an extra delivered soup indefinitely.
    payout=np.einsum('tls,l->ts',out[:,:,3].reshape(count,span,n),discount**np.arange(span,dtype='f'))
    end=out[span-1::span,:,11]*4.
    value=end.reshape(count,-1,copies)
    extra=(discount**span)*np.clip(value-value[:,:,[0]],-.86,.86)*bootstrap
    real=payout.reshape(count,-1,copies)
    regret=real-real[:,:,[0]]+extra
    ids=data[:,:,0].reshape(count,-1,copies)
    assert np.all((ids>=0)&(ids<96)),(int(ids.min()),int(ids.max()))
    parent=ids[:,:,[0]]
    valid=ids!=parent
    for i in range(1,copies):
        valid[:,:,i]&=~(ids[:,:,:i]==ids[:,:,[i]]).any(axis=2)
    if (ids==parent).any():
        err=np.abs(regret)[ids==parent]
        assert np.max(err)<.0004,(float(np.max(err)),len(err))
    valid&=np.abs(regret)>switch
    useful=valid.astype('f')
    # Scale within a matched set to keep kitchens with many baskets from
    # dominating the policy. Treat both directions of the comparison alike.
    weight=np.minimum(1.25,2.5/np.maximum(1,useful.sum(2,keepdims=True)))
    weight=weight*np.where(regret>0,1.,1.01)
    delta=np.sign(regret)*np.minimum(2.75,.14+np.log1p(np.abs(regret)/scale))
    idx=np.broadcast_to(np.arange(count,dtype='i')[:,None]*span*n+np.arange(n,dtype='i')[None,:],(count,n))
    z=np.zeros((count,n//copies,copies,8),'f')
    z[:,:,:,0]=ids;z[:,:,:,1]=parent;z[:,:,:,3]=delta;z[:,:,:,6]=weight
    old=data[:,:,12:14].reshape(count,-1,copies,2)
    paired=old-old[:,:,[0],:]
    z[...,5]=np.where(ids%16==parent%16,paired[...,1],paired[...,0])
    if valid.any():
        assert np.all(np.isfinite(z[...,5][valid]))
        assert np.max(np.abs(z[...,5][valid]))<60000
    z[:,:,:,7]=2.
    stats=[int(valid.sum()),int((valid&(regret>0)).sum()),int((valid&(np.mod(ids,16)==np.mod(parent,16))).sum()),float(np.max(regret,2).mean()),int((ids!=parent).sum())]
    return idx.reshape(valid.shape)[valid].copy(),z[valid].copy(),stats

def learn_rank(net,out,cfg,rng,span,copies,rate):
    ix,y,info=ranked(out,span,copies,cfg.gamma,cfg.boot,cfg.scale,cfg.gap)
    if len(ix)<30:return len(ix),info
    for j in range(cfg.passes):
        idx=rng.permutation(len(ix))
        for k in range(0,len(ix),net.batch):
            idx0=idx[k:k+net.batch]
            if len(idx0)<24:continue
            net.learn(ix[idx0],y[idx0],rate*cfg.ranklr,cfg.eta,0.,0.,0.,cfg.clip,cfg.norm,False)
    return len(ix),info
def extend(arg):
    for k,d in dict(freq=.66,boot=.82,ranklr=.77,scale=.135,gap=.011,passes=1,clones=.25).items():
        arg.add_argument('--'+k,type=type(d),default=d)
    arg.add_argument('--lengths',nargs='+',type=int,default=[25,40,50,80])

def warm(net):
    names=mix.students()
    bank=np.zeros((8+len(names),mix.NW),'f')
    for j,q in enumerate(names):
        bank[8+j]=mix.vector(q,None,None)
    net.peers.set(bank)
    return memo([mix.source(None,n) for n in names])
def swap(z,frac,copies,rng):
    if frac:
        c=len(z)//copies
        spot=rng.random(c)<frac
        # The task-based policies are deliberately sampled alongside the
        # independent actors that see only the item and person planes.
        a=np.where(rng.random(c)<.58,rng.integers(26,38,c),rng.integers(8,26,c))
        z[:,3]=np.repeat(np.where(spot,a,z[::copies,3]),copies)
    return z

