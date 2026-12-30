"""Replay observed handoff cases with both the CPU simulator and the inference implementation."""
from banyanboard30 import *
from banyan30 import Relay
from dynamics import step
from worldscore29 import data
def check(r,n,p):
    m,spec,k,partners,hz,idx,rng=data('dev',r)
    k,board,geo=layout(spec)
    dll=host()
    starts=np.ascontiguousarray(np.c_[hz[:n,0,:2],idx[:n,0]],'i')
    actions=np.ascontiguousarray(hz[:n,:,6:8],'i')
    x=np.empty((n,400,896),'f');h=np.empty((n,400,1040),'f')
    g=np.empty((n,400,16),'i');dec=np.empty_like(g)
    assert not dll.local30(geo.ctypes.data,n,starts.ctypes.data,actions.ctypes.data,x.ctypes.data,h.ctypes.data,g.ctypes.data,dec.ctypes.data)
    time0=time.perf_counter();elapsed=0.
    for j,(s,q,i)in enumerate(starts.tolist()):
        z=(*((q,s)if i else(s,q)),1,1,(23,23),())
        a=Relay(k,i)
        for t in range(400):
            a.observe(z,t)
            y,b,c,u=a.fields()
            raw=np.r_[b,u.ravel()]
            if not(np.allclose(y,x[j,t],rtol=1.e-5,atol=1.e-6) and np.allclose(raw,h[j,t],rtol=1.e-5,atol=1.e-6) and np.array_equal(c,g[j,t])):
                for k0,v,w in [('x',y,x[j,t]),('h',raw,h[j,t]),('d',c,g[j,t])]:
                    bad=np.flatnonzero(~np.isclose(v,w,rtol=1.e-5,atol=1.e-6))
                    if len(bad):print(k0,[(int(k),float(v[k]),float(w[k]))for k in bad[:12]])
                raise ValueError((j,t,z))
            begin=time.perf_counter();move=a.act(p);elapsed+=time.perf_counter()-begin
            a0,b0=map(int,actions[j,t])
            a.last=a0
            z=step(k,z,*((b0,a0)if i else(a0,b0)))[0]
    print(r,n*400,'states',round(time.perf_counter()-time0,1),'secs',round(1.e6*elapsed/(n*400),2),'us')
if __name__=='__main__':
    w=tuple(model_split(model_read(HOME/'nets/marlin/net1350.npz')).values())
    for r in sys.argv[1:]:check(int(r),8,w)

