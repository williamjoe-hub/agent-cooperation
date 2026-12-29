"""Compact offline validation. Run python -B build/qctest/check.py in project root."""
from pathlib import Path
import sys,os,json,time,ctypes as c,traceback,hashlib
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'build'/'newlayout'))
from core import kitchen, choose,Controller
from dynamics import initial,encode,decode,step
from arena.maps import generate,FAMILIES
import exact,numpy as np
from swarmteam import solve as baseline
model=dict(np.load(ROOT/'src'/'model.npz'))
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def peak():
    if os.name!='nt':
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
    class Metrics(c.Structure):
        _fields_=[('cb',c.c_ulong),('fault',c.c_ulong)]+[('p'+str(i),c.c_size_t) for i in range(8)]
    m=Metrics();m.cb=c.sizeof(m)
    assert c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1),c.byref(m),m.cb)
    return round(m.p0/1048576,2)
def run(job):
    f,seed=job
    res=dict(family=f,seed=seed)
    try:
        m=generate(f,seed) if f!='classic' else json.loads((ROOT/'public-maps.json').read_bytes())[seed]
        res['id']=m['id']
        obs=[initial(m,seed*17+i) for i in range(16)]
        for o in obs[1::2]:o["players"].reverse()
        k=kitchen(obs[0]);opt=choose(k.vector,model)
        zlist=[encode(k,o) for o in obs]
        teams=[exact.Team(opt) for _ in obs]
        t,w=time.process_time(),time.perf_counter()
        first=[team.pair(o) for team,o in zip(teams,obs)]
        res.update(cpu=round(time.process_time()-t,4),wall=round(time.perf_counter()-w,4))
        seqs=[t.actions for t in teams]
        ids_before=exact.records.cache_info()
        if ids_before.currsize:
            ids,edges,times,decisions,end=exact.records(k,8800)
            assert end<=8800 and len(ids)>=end and times[0].shape==(len(ids),)
            assert all(0<=idx<len(ids) and 0<=inc<=2 for idx,inc,_ in edges)
            for h,arr in enumerate(decisions[1:],1):
                assert arr.shape==(end,)
                active=times[h][:end]<=400
                assert np.all(arr[active]>=0) and np.all(arr[active]<len(edges))
            res.update(states=len(ids),expanded=end,edges=len(edges))
        else:
            res.update(states=0)
        score=[];counts=[];digest=hashlib.sha256()
        for n,(obs0,z,team,head) in enumerate(zip(obs,zlist,teams,first)):
            v=z
            ctrl=Controller(opt,True,True,0)
            old=baseline(k,z,400,opt)
            base=total=0
            for j in range(400):
                a=head if not j else team.pair(decode(k,z,j))
                assert len(a)==2 and all(type(x)==int and x in range(6) for x in a)
                digest.update(bytes(a))
                z,r=step(k,z,*a)
                total+=r
                b=old[j] if j<len(old) else ctrl.pair(decode(k,v,j))
                v,q=step(k,v,*b);base+=q
            assert total>=base,(n,base,total)
            score.append(total);counts.append(base)
        res.update(scores=score,base=counts,sha256=digest.hexdigest())
        for n in reversed(range(len(obs))):
            t=exact.Team(opt)
            assert t.pair(obs[n])==first[n] and t.actions==seqs[n]
        for n in (1,13):
            z=zlist[n]
            for t in range(37):
                z,_=step(k,z,t%6,(t*7+3)%6)
            assert exact.solve(k,z,363,opt)==baseline(k,z,363,opt)
        assert 'jax' not in sys.modules
        res.update(peak_mib=peak(),ok=True)
    except Exception:
        res.update(ok=False,trace=traceback.format_exc())
    print(res.get('id',seed),res.get('cpu'),res.get('wall'),res.get('peak_mib'),res.get('ok'),res.get('trace',''),flush=True)
    return res

if __name__=='__main__':
    jobs=[('ring',42034),('bottleneck',42035),('multiroom',42035),('ring',9202),('ring',9204),('multiroom',9203),('bottleneck',13512),('multiroom',13511)]
    jobs+=[(f,i) for i in [1000007,2147483593,947352] for f in FAMILIES]
    jobs+=[('classic',i) for i in [3,0,2,1]]
    start=time.perf_counter()
    report=dict(sha256={p.name:sha(p) for p in [Path(exact.__file__),Path(__file__),*[ROOT/'src'/f for f in ['core.py','team.py','swarmteam.py','dynamics.py','model.npz','arena/maps.py']]]},tests=[])
    with ProcessPoolExecutor(2,max_tasks_per_child=1) as pool:
        for item in pool.map(run,jobs):
            report['tests'].append(item)
            report['seconds']=round(time.perf_counter()-start,3)
            (OUT/'results.json').write_text(json.dumps(report,indent=2))
