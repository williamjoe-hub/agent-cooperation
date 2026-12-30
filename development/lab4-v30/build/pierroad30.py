"""Compare steering rules with identical learned task weights and matched starts."""
from pierscore30 import *
from atlaseval30 import prep
import collections
@lru_cache(1)
def road():
    d=c.CDLL(str(P/'pierpass30.dll'))
    for name in 'prepare24 setup25 bank24 local30 replay30'.split():
        a=getattr(host(),name);b=getattr(d,name);b.argtypes=a.argtypes;b.restype=a.restype
    d.set30.argtypes=[c.c_int];d.set30.restype=None
    return d
def work(a):
    dll=road()
    if a.m>0:
        team,ids,u,hz,b,groups=samples(a.m,['chalk','stove','rust'])
        f=tr.file;tr.file=lambda m,key:team[key];tr.setup(dll,a.m,team);tr.file=f
        g=layout(public()[a.m])[-1];ref=b
    dst=HOME/'studies'/'passgrid';dst.mkdir(exist_ok=True,parents=True)
    nets={q:model_read(HOME/'nets'/a.name/f'net{q}.npz')for q in a.steps}
    sums=collections.defaultdict(list)
    for r in ([a.m]if a.m>0 else (a.maps or [j for j in range(40)if j%5 in (0,1)])):
        budget(a.guard)
        if not a.m:g,ids,u,hz,b,ref=prep(r,a.style,dll)
        n=len(ids)
        for code,net in nets.items():
            for mode in a.modes:
                dll.set30(mode)
                f=dst/f'{a.m}-{r}-{a.name}-{code}-{mode}-{a.style}-{a.mix}.npz'
                if f.exists():
                    with np.load(f)as z:
                        assert np.array_equal(z['ref'],ref)and np.array_equal(z['ids'],ids)
                        out=z['res']
                else:
                    out=np.empty((n,6),'i2')
                    ok=dll.replay30(g.ctypes.data,n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,net.ctypes.data,out.ctypes.data,-1,a.mix,None)
                    assert 0<=ok<max(10,n*.3),(ok,n)
                    np.savez_compressed(f,res=out,ids=ids,base=b,ref=ref)
                v=out[:,0];delta=int((v-ref).sum())
                row=[delta,n,int((v==0).sum()),float(out[:,1].mean()),float(out[:,2].mean()),int((v-b).sum())]
                sums[(r if a.m else r%5),code,mode].append(row)
                if a.m:print(a.m,code,mode,*np.round(row,2),flush=True)
        if not a.m:print('done',r,time.strftime('%H:%M:%S'),flush=True)
    for key,rows in sorted(sums.items()):
        s=np.sum(rows,0);print('pass',*key,'gain %+d/%d zero %d jam %.2f stall %.2f gale %+d'%(s[0],s[1],s[2],s[3]/len(rows),s[4]/len(rows),s[5]),[q[0]for q in rows])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name');a.add_argument('steps',nargs='+',type=int)
    a.add_argument('--modes',nargs='+',type=int,default=[0,1,3,7,15,39,47,71,135])
    a.add_argument('--maps',nargs='+',type=int);a.add_argument('--style',type=int,default=-1);a.add_argument('--guard',type=int,default=2280)
    a.add_argument('--mix',type=int,default=1)
    work(a.parse_args())
