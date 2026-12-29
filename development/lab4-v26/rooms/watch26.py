from transit26 import *
def solvew(lib,style,opt,a):
    start=time.perf_counter();cpu=time.process_time();cap=a.cap
    keys=np.empty(cap,'u8');ends=np.empty(a.maxrows,'u8');stats=np.empty(12,'i')
    lib.watch26.argtypes=[I,I,I,c.c_float,I,I,I,I,I,U,U,U];lib.watch26.restype=I
    r=lib.watch26(style,opt,cap,a.gamma,a.iters,a.reps,a.take,a.horizon,a.maxrows,*(x.ctypes.data for x in [keys,ends,stats]))
    assert r>=0
    print('watch',style,opt,stats.tolist(),'elapsed',round(time.perf_counter()-start,2),'cpu',round(time.process_time()-cpu,3),flush=True)
    keys=np.sort(keys[:stats[10]])
    ends=np.sort(ends[:stats[11]])
    folder=ACT/a.out;folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'g{style}-{opt}.npz',keys=keys,ends=ends)
    save(folder/f'g{style}-{opt}.json',dict(params=vars(a),stats=stats.tolist(),time=time.perf_counter()-start,cpu=time.process_time()-cpu))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('--lib',default='watch26');p.add_argument('--gamma',type=float,default=.995)
    p.add_argument('--cap',default=320000,type=int);p.add_argument('--iters',default=170,type=int)
    p.add_argument('--style',type=int,nargs='+',default=[0,1]);p.add_argument('--opt',type=int,nargs='+',default=[0])
    p.add_argument('--reps',type=int,default=1700);p.add_argument('--take',type=int,default=25000);p.add_argument('--horizon',type=int,default=128)
    p.add_argument('--maxrows',type=int,default=550000)
    a=p.parse_args();guard(4200)
    lib=dll26(a.lib)
    for g in a.style:
        for h in a.opt:
            guard(4200)
            solvew(lib,g,h,a)
