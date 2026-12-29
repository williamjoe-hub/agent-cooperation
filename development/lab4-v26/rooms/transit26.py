from train26 import *
def dll26(name):
    lib=c.CDLL(str(ACT/(name+'.dll')))
    lib.prepare24.argtypes=[I,I,I,U,U,I];lib.prepare24.restype=I
    lib.solve26.argtypes=[I,I,I,c.c_float,I,U,U,U];lib.solve26.restype=I
    grid=np.array(initial(public()[9],91)['objects'],'i').ravel()
    assert lib.prepare24(1,9,len(grid),grid.ctypes.data,None,0)==2
    return lib
def solve(lib,style,opt,a):
    start=time.perf_counter();cpu=time.process_time();cap=a.cap
    keys=np.empty(cap,'u8');v=np.empty(cap,'f');stats=np.empty(5,'i')
    r=lib.solve26(style,opt,cap,a.gamma,a.iters,*(x.ctypes.data for x in [keys,v,stats]))
    assert r>=0
    n,m,n0,ok,epochs=map(int,stats)
    keys=keys[:n];v=v[:n]
    f=np.flatnonzero(keys%256!=255)
    s=v[:n0];score=s*(1.-a.gamma)*400
    print('row',style,opt,stats.tolist(),'roots',np.round(np.quantile(score,[0,.1,.25,.5,.9,1]),3),'elapsed',round(time.perf_counter()-start,2),'cpu',round(time.process_time()-cpu,3),flush=True)
    y=f[np.argsort(keys[f])]
    folder=ACT/a.out;folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'g{style}-{opt}.npz',keys=keys[y],v=v[y])
    save(folder/f'g{style}-{opt}.json',dict(params=vars(a),stats=stats.tolist(),time=time.perf_counter()-start,cpu=time.process_time()-cpu,roots=score.tolist()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('--lib',default='transit26');p.add_argument('--gamma',type=float,default=.993)
    p.add_argument('--cap',default=600000,type=int);p.add_argument('--iters',default=146,type=int)
    p.add_argument('--style',type=int,nargs='+',default=[0,1]);p.add_argument('--opt',type=int,nargs='+',default=[0])
    a=p.parse_args();guard(3600)
    lib=dll26(a.lib)
    for g in a.style:
        for h in a.opt:
            guard(3600)
            solve(lib,g,h,a)
