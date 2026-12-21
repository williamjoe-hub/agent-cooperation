"""Compare actual V10 and V11 packages, with paired exogenous partner noise."""
import os, sys, json, hashlib, time, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

D = Path(__file__).resolve().parent
R = D.parents[1]
V = R/'v10' if (R/'v10').is_dir() else R.parent/'lab4-v10'
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

BOARDS = [7, 9, 11983107, 11983108]
PEERS = ['drift','cargo','steps','coop']
NOISE = [.10,.20,.10,.20]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def work(v):
    dest = R/'base' if v==10 else R/'src'
    archive = dest/'oj.zip' if v == 10 else R/'oj.zip'
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            assert z.read(n) == (dest/n).read_bytes()
    sys.path[:0] = [str(dest),str(R/'src'),str(V/'build')]
    import submission, numpy
    from dynamics import initial, step, encode, decode
    from core import kitchen
    from arena.maps import generate
    import lab10
    sys.path.insert(0,str(dest))
    assert Path(submission.__file__).resolve().parent==dest
    global agent, public, sim, np, peer, sha
    agent = submission.Agent(dest)
    public = lab10.public()
    sim = initial, step, encode, decode, kitchen, generate
    np = numpy
    peer = lab10.peer
    sha = digest(archive)

def roll(args):
    v,b,name,tag=args
    stamp=time.perf_counter()
    initial,step,encode,decode,kitchen,generate=sim
    spec=public[b] if b in (7,9) else generate('bottleneck',b)
    assert spec['family']==('multiroom' if b==9 else 'bottleneck')
    k=kitchen(initial(spec,1))
    teammate=peer(name)
    seeds=[19171170+b*10+j for j in range(len(NOISE))]
    seq=[]
    for i in (0,1):
        agent.reset([s+i+101 for s in seeds],i)
        teammate.reset([s+102-i for s in seeds],1-i)
        rng=np.random.default_rng(seeds[0]+914+i)
        masks=rng.random((400,len(seeds)))<np.array(NOISE)
        noise=rng.integers(0,6,size=masks.shape)
        obs=[initial(spec,s) for s in seeds]
        for o in obs[2:]:o['players'].reverse()
        states=[encode(k,o) for o in obs]
        scores=[0]*len(seeds)
        same=[0]*len(seeds)
        peak=0.
        for t in range(400):
            start=time.perf_counter()
            act=agent.act_batch(obs)
            peak=max(peak,time.perf_counter()-start)
            other=teammate.act_batch(obs)
            for j,z in enumerate(states):
                p=int(noise[t,j]) if masks[t,j] else int(other[j])
                w,r=step(k,z,*((p,act[j]) if i else (act[j],p)))
                scores[j]+=int(r)
                same[j]+=int(w==z)
                states[j]=w
                obs[j]=decode(k,w,t+1)
        for j,s in enumerate(seeds):
            seq.append(dict(role=i,seed=s,p=NOISE[j],noise=int(masks[:,j].sum()),score=scores[j],stalled=same[j],peak=peak))
    obj=dict(v=v,board=b,name=name,sha=sha,games=seq,seconds=time.perf_counter()-stamp)
    (D/f'{tag}-{v}-{b}-{name}.json').write_text(json.dumps(obj))
    print(v,b,name,round(obj['seconds'],2),sum(x['score'] for x in seq),flush=True)
    return obj

if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else 'run'
    for v in [10,11]:
        with ProcessPoolExecutor(3,initializer=work,initargs=(v,)) as ex:
            rows=list(ex.map(roll,[(v,b,n,tag) for n in PEERS for b in BOARDS]))
    print('Done',flush=True)

