from transitscore30 import *
from transit30 import Pilot
from dynamics import step
import atlasmake30 as charts
def run(m,n=4,name='wagonpilot',tick=3):
    spec=public()[m]if m<10 else charts.nc.terrain(m)
    demo=HOME/'teaching'/f'board{m}_934725.npz' if m<10 else charts.DIR/f'{m}.npz'
    k,board,geo=layout(spec)
    geo=road.encode(k,mix.local(k,geo))
    with np.load(demo)as f:
        pos=np.ascontiguousarray(np.c_[f['pair'][:n],f['config'][:n,0]],'i')
        act=np.ascontiguousarray(f['data'][:n,:,:2],'i')
    x=np.zeros((n,400,1792),'f');h=np.zeros((n,400,1568),'f');d=np.zeros((n,400,16),'i');moves=np.empty_like(d)
    dll=host()
    dll.local30(geo.ctypes.data,n,pos.ctypes.data,act.ctypes.data,x.ctypes.data,h.ctypes.data,d.ctypes.data,moves.ctypes.data)
    target=HOME/'nets'/name/f'net{tick}.npz'
    p=tuple(model_split(model_read(target) if target.is_file()else model_init(225719)).values())
    start=time.perf_counter();elapsed=0
    for j,(a,b,i)in enumerate(pos.tolist()):
        z=(*( (b,a) if i else(a,b)),1,1,(23,23),())
        g=Pilot(k,i)
        for t in range(400):
            g.observe(z,t)
            prev=g.option;g.option=-1
            xa,h0,da,r,parts=g.features2()
            ha=np.zeros(1568,'f');ha[:16]=h0;ha[16:1040]=r.ravel();ha[1040:1200]=xa[896:1056];ha[1312:]=xa[1408:1664]
            for y,c in enumerate(da):
                target=ha[1200+6*y:1206+6*y]
                target[:]=-100.
                if h0[y]<-40.:continue
                key=g.priorities(y,c,parts)
                if isinstance(key,int):target[key]=0.
                else:target[:]=key
            g.option=prev
            if not (np.allclose(xa,x[j,t],atol=2.e-6)and np.allclose(ha,h[j,t],atol=2.e-6)and np.array_equal(da,d[j,t])):
                print('error',m,j,t,z)
                for c0,y,y0 in [('x',xa,x[j,t]),('h',ha,h[j,t]),('dest',da,d[j,t])]:
                    print(c0,[(int(r),float(y[r]),float(y0[r]))for r in np.flatnonzero(~np.isclose(y,y0,atol=2.e-6))][:16])
                raise ValueError()
            begin=time.perf_counter();g.macro(p);elapsed+=time.perf_counter()-begin
            a,b=map(int,act[j,t]);g.last=a
            z=step(k,z,*((b,a)if i else(a,b)))[0]
    print(m,'observations',n*400,'time',round(time.perf_counter()-start,2),'inference us',round(1.e6*elapsed/(400*n),2))
if __name__=='__main__':
    for m in sys.argv[1:]:run(int(m))
