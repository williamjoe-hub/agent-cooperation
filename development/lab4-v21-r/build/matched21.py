"""Wall time and process CPU time for concurrent runs of the same isolated 16-episode test."""
from lab21 import *
from tempfile import TemporaryDirectory
import ctypes as c
def bench(fast):
    zip_path=(R/'fast'if fast else R)/'oj.zip'
    if os.name=='nt':
        dll=c.windll.kernel32
        mask,system=c.c_size_t(),c.c_size_t()
        proc=c.c_void_p(-1)
        assert dll.GetProcessAffinityMask(proc,c.byref(mask),c.byref(system))
        pool=[1<<j for j in range(64) if mask.value>>j&1]
        assert dll.SetProcessAffinityMask(proc,c.c_size_t(pool[-1-2*fast]))
    with TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path) as z:z.extractall(td)
        sys.path.insert(0,td)
        from submission import Agent
        from dynamics import initial,encode,decode,step
        from core import kitchen
        import cross
        assert Path(cross.__file__).resolve().parent==Path(td).resolve()
        a=Agent(td)
        spec=generate("multiroom",5718827)
        k=kitchen(initial(spec,0))
        seeds=[1583713+15*41+j*1921 for j in range(16)]
        results=[]
        for i in (0,1):
            b=peer('lagoon')
            a.reset([s+1+i for s in seeds],i)
            b.reset([s+2-i for s in seeds],1-i)
            obs=[initial(spec,s)for s in seeds]
            for x in obs[1::2]:x['players'].reverse()
            world=[encode(k,x)for x in obs]
            acts=bytearray()
            score=[0]*16
            wall=[];cpu=[]
            for t in range(400):
                start=time.perf_counter()
                c0=time.process_time()
                u=a.act_batch(obs)
                cpu.append(time.process_time()-c0)
                wall.append(time.perf_counter()-start)
                acts.extend(u)
                v=b.act_batch(obs)
                if i:u,v=v,u
                for j,state in enumerate(world):
                    world[j],r=step(k,state,u[j],v[j])
                    score[j]+=r
                    obs[j]=decode(k,world[j],t+1)
                if t%100==99:print(fast,i,t+1,sum(cpu),sum(wall),flush=True)
            results.append(dict(orders=score,actions=hashlib.sha256(acts).hexdigest(),n=len(acts),seconds=sum(wall),cpu=sum(cpu),batch=max(wall)))
    return dict(archive=sha(zip_path),rows=results)
def verify(v):
    for j,(x,y) in enumerate(zip(v[0]['rows'],v[1]['rows'],strict=True)):
        assert x['orders']==y['orders'] and x['actions']==y['actions'] and x['n']==y['n']==6400
        assert x['orders']==read(R/'logs/longroom.json')['rows'][j]['counts']
    assert v[0]['archive']==freeze(R/'src') and v[1]['archive']==freeze(R/'fast/src')
if __name__=='__main__':
    if 'stats' in sys.argv:verify(read(R/'logs/matched.json'))
    else:
        with ProcessPoolExecutor(2,max_tasks_per_child=1) as pool:v=list(pool.map(bench,(0,1)))
        verify(v)
        save(R/'logs/matched.json',v)

