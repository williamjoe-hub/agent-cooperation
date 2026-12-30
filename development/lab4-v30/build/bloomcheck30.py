from bloomtrain30 import *
from types import SimpleNamespace

def check():
    budget(3730)
    rng=np.random.default_rng(83791823)
    cfg=SimpleNamespace(n=96,low=.98,high=1.02,augment=.94,bias=0,families=[4,2],extra=104)
    charts=Charts(cfg)
    path=HOME/'nets/jasmine/net8000.npz'
    assert sha(path)==read(path.parent/'current.json')['checkpoints']['8000']
    net=Trainer(cfg.n,3072,model_read(path))
    equal=branches=diverge=frames=0
    for m in (charts.maps[0],charts.maps[3],charts.maps[-3],charts.maps[-1]):
        k=6;h=50
        z=charts.sample(m,net,rng,k)
        assert (z.reshape(-1,k,6)==z[::k,None]).all()
        out,trace,u=net.rollout(z,int(rng.integers(1,1<<30)),span=h,copies=k,debug=True)
        assert np.isfinite(out).all()
        obs=trace.reshape(8,h,-1,k,12)
        assert (obs[:,0,:,:,:6]==obs[:,0,:,:1,:6]).all()
        assert np.allclose(out[::h,:,2].reshape(8,-1,k),out[::h,::k,None,2])
        assert np.mean(np.abs(out[h-1:-1:h,:,11]))>.01
        ref=out[h-1:-1:h,::k,11]; nxt=out[h::h,::k,2]
        assert np.max(np.abs(ref-nxt))<.012,(ref-nxt).max()
        for j in range(1,k):
            same=obs[:,0,:,0,8]==obs[:,0,:,j,8]
            eq=(obs[:,:,:,0,:]==obs[:,:,:,j,:]).all(axis=(1,3))
            equal+=int((eq&same).sum())
            branches+=int(same.sum())
            diverge+=int((~same).sum())
        idx,v=targets(out,False,h,k,.96,.996,rng,1.25)
        assert np.isfinite(v).all() and abs(v[:,3].std()-1.)<.25
        frames+=out.shape[0]*out.shape[1]
        print(m,len(idx),round(float(out[:,:,4].sum(0).mean()),3),flush=True)
    net.close()
    print('state frames',frames,'same decisions',equal,branches,'different',diverge,flush=True)
    assert equal>branches*.995 and diverge>=80
if __name__=='__main__':check()

