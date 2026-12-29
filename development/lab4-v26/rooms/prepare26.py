from cover26 import *
import shutil
def convert():
    dst=W/'fit'
    for name,e in [('basil',1100),('clove',1500),('basilica',1200),('granary',1100)]:
        shutil.copyfile(W/'act'/name/f'net{e}.npz',dst/(name+'26.npz'))
    path=dst/'deli26.npz'
    if path.exists():return
    table=read_table({'joint':'deli','bring':'deli'})
    data={}
    for name,(k,a)in table.items():
        assert k.dtype==np.uint64
        data['k_'+name]=np.diff(k,prepend=np.uint64(0));data['a_'+name]=a
    print('raw size',sum(v.nbytes for v in data.values())/2**20,flush=True)
    np.savez_compressed(path,**data)
    tic=time.perf_counter()
    from ledger26 import ledger
    r=ledger(path)
    for name,(k,a)in r.items():
        x,b=table[name];assert np.array_equal(x,k) and np.array_equal(a,b)
    print('packed size',path.stat().st_size/2**20,'loading',time.perf_counter()-tic,flush=True)
if __name__=='__main__':guard(4200);convert()
