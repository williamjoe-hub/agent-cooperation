from lab9 import *
from dual9 import dual
from transfer8 import solve,realized
from core import kitchen,choose
from dynamics import encode,initial,step
def test(arg):
    m,idx,n=arg
    seed=763280+idx*22
    rows=[]
    for s in range(seed,seed+n):
        start=time.perf_counter()
        x=initial(m,s)
        if (s-seed)%2:x['players'].reverse()
        k=kitchen(x)
        with np.load(R/'base/model.npz') as w:opt=choose(k.vector,dict(w))
        z=encode(k,x)
        path=solve(k,z,400,opt)
        for pair in path[:5]:z,d=step(k,z,*pair)
        t=time.perf_counter()
        old=path[5:]
        new=dual(k,z,395,opt,old)
        e=time.perf_counter()
        rows.append(dict(seed=s,old=realized(k,z,old,395,opt),new=realized(k,z,new,395,opt),before=t-start,after=e-t))
    print(m['id'],sum(r['new']-r['old']for r in rows),round(sum(r['after']for r in rows),2),flush=True)
    return dict(map=m['id'],rows=rows)
if __name__=='__main__':
    maps=[generate(f,s)for s in range(711015,711021)for f in ('ring','bottleneck','multiroom','open')]
    with ProcessPoolExecutor(4) as pool:
        save(D/'dual.json',list(pool.map(test,[(m,i,8)for i,m in enumerate(maps)])))
