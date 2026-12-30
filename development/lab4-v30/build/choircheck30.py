"""Independent finite directional derivative and rollout parity checks."""
from choirscore30 import *
def test():
    dll=host();u=c.c_void_p
    dll.gradient30.argtypes=[u,u,u,u,u,c.c_float];dll.gradient30.restype=c.c_int
    rng=np.random.default_rng(28315)
    def eps(x):
        e=np.exp(x-x.max());return e/e.sum()
    err=[];same=0
    for j in range(900):
        h=np.zeros(1568,'f');h[:16]=rng.uniform(-2,1,16)
        count=rng.integers(1,17)
        h[count:16]=-100
        a=rng.uniform(-2,0,(16,6));keep=rng.random((16,6))<.42
        keep[np.arange(16),rng.integers(6,size=16)]=True
        h[1200:1296]=np.where(keep,a,-100).ravel()
        h[1296:1302]=rng.uniform(-2,0,6)
        y=rng.normal(size=288).astype('f');eta=1.14;g=rng.normal(size=6).astype('f')
        d=np.zeros(288,'f');prob=np.zeros(6,'f')
        ok=keep[:count].any(0)
        def ref(y):
            y=y.astype('d')
            task=eps((h[:count]+y[:count])*eta)
            shift=np.r_[y[96:101],0][None,:]
            C=np.array([eps(x) for x in np.where(keep,(a+shift)*eta,-500)[:count]])
            raw=(task@C)[ok]
            return np.log(raw)+eta*(h[1296:1302][ok]+.48*y[272:278][ok])
        g[~ok]=0.;g[ok]-=g[ok].mean()
        arg=dll.gradient30(*(x.ctypes.data for x in (y,h,g,d,prob)),eta)
        nominal=eps(ref(y))
        assert np.max(abs(nominal-prob[ok]))<3.e-6
        assert prob.argmax()==arg
        v=rng.normal(size=288);e=.000001
        fd=(ref(y+v*e)-ref(y-v*e))@g[ok]/(2*e)
        err.append(abs(d@v-fd))
    print('checked',len(err),'gradient max',np.max(err),'rms',np.mean(np.square(err))**.5)
    assert np.max(err)<1.e-5
if __name__=='__main__':test()
