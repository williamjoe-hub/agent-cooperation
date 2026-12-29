"""Cold-start 16 simultaneous self-play episodes. Each test child has one CPU."""
from lab22 import *
import subprocess,ctypes
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
def worker(directory):
    import ctypes as c
    if os.name=='nt':
        k=c.windll.kernel32
        mask,system=c.c_size_t(),c.c_size_t()
        proc=c.c_void_p(-1)
        assert k.GetProcessAffinityMask(proc,c.byref(mask),c.byref(system))
        bits=[1<<n for n in range(64) if mask.value>>n&1]
        assert k.SetProcessAffinityMask(proc,c.c_size_t(bits[0]))
    sys.path.insert(0,directory)
    from submission import Agent
    from core import kitchen
    from dynamics import decode,encode,initial,step
    m=json.loads(sys.stdin.read())
    assert Path(sys.modules['submission'].__file__).resolve().parent==Path(directory)
    agent=Agent(directory)
    seeds=[712234+l for l in range(16)]
    agent.reset(seeds,0)
    obs=[initial(m,s)for s in seeds]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    times=[];cpu=[]
    # A single policy instance computes both components of its expected pair.
    # Never reuse the second role's pre-warmed cache for a timing measurement.
    z=[encode(k,x)for x in obs]
    for t in range(25):
        start=time.perf_counter();u=time.process_time()
        ans=agent.act_batch(obs)
        cpu.append(time.process_time()-u);times.append(time.perf_counter()-start)
        for j,e in enumerate(agent.sessions):
            assert e.active and e.expected is not None
            z[j]=e.expected
            obs[j]=decode(k,z[j],t+1)
    print(json.dumps(dict(layout=m['id'],seconds=times,cpu=cpu)))
if __name__=='__main__':
    if '--stage' in sys.argv:R=R/'revised'
    if '--release' in sys.argv:R=R/'release'
    if len(sys.argv)>1 and '--stage' not in sys.argv and '--release' not in sys.argv:worker(sys.argv[1])
    else:
        maps=layouts()[10:]+[generate(f,s)for f in FAMILIES for s in (9215891,9215892)]
        results=[]
        src=R/'src'
        with TemporaryDirectory()as t:
            with zipfile.ZipFile(R/'oj.zip')as z:z.extractall(t)
            for m in maps:
                out=subprocess.run([sys.executable,'-E','-B',str(Path(__file__).resolve()),str(Path(t).resolve())],input=json.dumps(m),text=True,capture_output=True)
                if out.returncode:raise RuntimeError(out.stderr)
                row=json.loads(out.stdout)
                print(m['id'],max(row['seconds']),flush=True)
                results.append(row)
        save(R/'logs/cold22.json',dict(archive=freeze(src),rows=results))








