from cases22 import *
import pulse22
def run(job):
    fn,cap,n=job
    d=pickle.loads(zlib.decompress(fn.read_bytes()))
    k=kitchen(initial(d['layout'],0))
    rows=[]
    for j,(z,path,opt)in enumerate(d['sample'][:n]):
        st=time.perf_counter()
        c=pulse22.search(k,z,path,375,opt,cap)
        t=time.perf_counter()-st
        a=realized(k,z,path,375,opt)
        b=realized(k,z,c,375,opt)
        assert b>=a
        rows.append((a,b,t))
    print(fn.stem,*[round(sum(r[i]for r in rows),3)for i in range(3)],flush=True)
    return fn.stem,rows
if __name__=='__main__':
    tag,which,cap,n=sys.argv[1:]
    fs=list(sorted((D/'cache').glob(which+'*.bin')))
    with ProcessPoolExecutor(2)as pool:answer=list(pool.map(run,[(fn,int(cap),int(n))for fn in fs]))
    (D/(tag+'.json')).write_text(json.dumps(dict(answer)))

