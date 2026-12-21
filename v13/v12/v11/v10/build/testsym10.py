from lab10 import *
from core import kitchen,choose
from dynamics import encode,initial,step
from symmetry10 import upgrade
from transfer8 import solve,realized
def test(arg):
    m,idx,n=arg
    seed=563280+idx*22
    rows=[]
    for s in range(seed,seed+n):
        x=initial(m,s)
        if (s-seed)%2:x['players'].reverse()
        k=kitchen(x)
        with np.load(R/'base/model.npz') as w:opt=choose(k.vector,dict(w))
        z=encode(k,x)
        path=solve(k,z,400,opt)
        results=[realized(k,z,path,400,opt)];times=[]
        for t in range(8):
            if t in (5,7):
                start=time.perf_counter()
                path=path[:t]+upgrade(k,z,400-t,opt,path[t:],t==7,True)
                times.append(time.perf_counter()-start)
                results.append(realized(k,z,path[t:],400-t,opt))
            z,d=step(k,z,*path[t])
        rows.append(dict(seed=s,orders=results,seconds=times))
    print(m['id'],np.sum([r['orders'] for r in rows],axis=0),np.round(np.sum([r['seconds'] for r in rows],axis=0),3),flush=True)
    return dict(map=m['id'],rows=rows)
if __name__=='__main__':
    maps=[generate(f,s)for s in range(721015,721021)for f in ('ring','bottleneck','multiroom','open')]
    with ProcessPoolExecutor(6) as pool:
        save(D/'sym.json',list(pool.map(test,[(m,i,10)for i,m in enumerate(maps)])))
