from pierscore30 import *
import atlasmake30 as charts
def test(name,tick,m,n=96,kmax=1,dll=None,option=0):
    paths=charts.catalogue()[m]
    layout0=charts.nc.terrain(m)
    k,board,geo=layout(layout0)
    if dll is None:dll=host()
    assert dll.prepare24(1,k.w,len(board),board.ctypes.data,None,0)==2
    dll.setup25()
    bank=tr.joined(tr.pad(f,len(board))for f in paths);dll.bank24(len(paths),bank.ctypes.data)
    p=model_read(HOME/'nets'/name/f'net{tick}.npz')
    rng=np.random.default_rng(8141+73*m);z=config(n,seats(k),paths,rng,1,1.,1.)
    z[:,1:3]+=rng.integers(0,4,(n,2),dtype='i')
    meta=np.ascontiguousarray(z[:,[0,3,5]],'i2')
    draws=np.ascontiguousarray(np.random.default_rng(15891+91*m).random((400,n,2),dtype='f')[:,:,1].T)
    orig=np.zeros((n,400,24),'i2');orig[:,0,:2]=z[:,1:3];orig[:,0,2:4]=1;orig[:,0,4:6]=23
    view=np.zeros((n,400,5),'i2');res=np.empty((n,6),'i2')
    status=dll.replay30(geo.ctypes.data,n,meta.ctypes.data,draws.ctypes.data,orig.ctypes.data,p.ctypes.data,res.ctypes.data,0,option,view.ctypes.data)
    assert status==0,status
    print(name,tick,m,np.mean(res,0).round(2),(res[:,0]==0).sum(),list(geo[:11]))
    if kmax:print('\n'.join(layout0['grid']))
    for j in np.argsort(-res[:,1])[:kmax]:
        print(j,res[j],z[j,:4])
        s,q=z[j,1:3]
        def go(s,a):return int(geo[384+4*s+a])if a<4 else s
        for t,(a,b,h,goal,r) in enumerate(view[j][:37]):
            x=go(s,a);y=go(q,b)
            col=x//4==y//4 or x//4==q//4 and y//4==s//4
            print(t,s//4,q//4,'UDRL.I'[a]+'UDRL.I'[b],h,goal,'*'if col else'')
            if col:x=s//4*4+x%4;y=q//4*4+y%4
            s,q=x,y
    return res
if __name__=='__main__':test(sys.argv[1],*map(int,sys.argv[2:]))
