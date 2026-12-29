from eval25 import *
import option25 as py
def run(m,tag,group,limit=24):
    lib=go()
    lib.step25.argtypes=[U,I,I,I,U,U,U];lib.step25.restype=I
    a=setup(lib,m,group)
    if not a:return
    name,w=next(models([tag]))
    out,acts=evaluate(lib,a,w)
    model,stepid=tag.split(':')
    with np.load(HOME/model/f'net{stepid}.npz')as v:
        net=[v[k]for k in 'AaBbCc']
    cfg=spec(m);k=kitchen(initial(cfg,3))
    n=len(initial(cfg,3)['objects'])*k.w
    X=np.zeros(224,'f');h=np.zeros(9,'f')
    buf=np.zeros(n+6,'i')
    t0=time.perf_counter();events=0
    for j,((i,q,p0,p1),tr)in enumerate(zip(a[0][:limit].tolist(),acts)):
        z=(p0,p1,1,1,(23,)*len(k.pots),())
        mem=py.Memory();last=-1
        for t,r in enumerate(tr):
            mem.observe(k,z,i,t)
            buf.fill(0);buf[:4]=z[:4];buf[4:6]=(*z[4],23)[:2]
            for c,b in z[5]:buf[6+c]=b
            ref=lib.step25(buf.ctypes.data,i,t,last,w.ctypes.data,X.ctypes.data,h.ctypes.data)
            def debug(f,prior,opt,menu):
                assert ref>9,(m,i,t,ref,opt,mem.option)
                idx=np.flatnonzero(np.abs(X[:len(f)]-f)>2e-5)
                if len(idx):
                    print('features',m,j,i,t,z,ref,idx,X[idx],[f[g]for g in idx],menu,flush=True)
                    raise SystemExit(3)
                assert abs(X[len(f):]).sum()==0
                assert np.max(np.abs(h-prior))<.001,(h,prior)
                if ref//10-1!=opt: print('choice',m,j,i,t,ref,opt,flush=True)
            a0=py.choose(k,z,i,mem,net,debug)
            if ref>=10:events+=1
            assert ref%10==r//6==a0,(m,i,j,t,z,ref,a0,r)
            last=mem.last=a0
            z,d=step(k,z,*((int(r%6),a0)if i else (a0,int(r%6))))
    print('pass',m,tag,min(len(a[0]),limit),events,round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
    for pair in sys.argv[1:]:
        m,t,g,n=pair.split('-')
        run(int(m),t,g,int(n))

