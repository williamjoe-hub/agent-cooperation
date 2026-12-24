from fit17 import *
import sys
def train(job):
    m,k,n,c,peers,exe=job
    tag='graph'+m+'-'+str(k)
    name=D/'graph'/tag
    seed=71003+int(m)*3541+k*1955
    start=P16/'build/train'/(('remember'+m+'-3650' if k==2 else 'broaden'+m+'-3600')+'.raw')
    pg=D/'train'/('belief'+m+'.bin')
    data=prepare(m,peers)
    cmd=[str(exe),str(name.with_suffix('.dat')),str(seed),str(k),str(c),str(n),str(start),str(pg)]
    p=subprocess.run(cmd,input=data,capture_output=True)
    if p.returncode:raise RuntimeError((tag,p.returncode,p.stderr[-500:]))
    trace=[list(map(float,row.split()))for row in p.stdout.decode().splitlines()]
    raw=np.fromfile(name.with_suffix('.dat'),np.dtype([('key','<u8'),('move','u1'),('margin','u1'),('n','u1'),('q','u1'),('spare','i4')]))
    order=np.argsort(raw['key'])
    np.savez_compressed(name.with_suffix('.npz'),**{p:raw[p][order] for p in ('key','move','margin','n')})
    save(name.with_suffix('.json'),dict(m=m,k=k,seed=seed,episodes=n,capacity=c,inputs=hashlib.sha256(data).hexdigest(),model=sha(start),peers=sha(pg) if k==2 else None,trace=trace))
    print(tag,trace[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',nargs='+')
    p.add_argument('--styles',type=int,nargs='+',default=[1,2,0])
    p.add_argument('--cap',type=int,default=370000)
    p.add_argument('--episodes',type=int,default=650)
    p.add_argument('--compile',action='store_true')
    p.add_argument('--workers',type=int,default=5)
    c=p.parse_args()
    root=D/'graph'
    root.mkdir(exist_ok=True)
    exe=D/('atlas17.exe' if os.name=='nt'else 'atlas17')
    if c.compile or not exe.exists():
        (D/'trunk17.h').write_bytes((D/'fork17.cpp').read_bytes().split(b'int main(')[0])
        exe=compile_policy('atlas17')
    bank=makepool()
    with ThreadPoolExecutor(c.workers)as pool:list(pool.map(train,[(m,k,c.episodes,c.cap,bank,exe)for k in c.styles for m in c.maps]))

