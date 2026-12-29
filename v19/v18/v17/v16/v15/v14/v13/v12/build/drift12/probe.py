"""Independent partners for comparing local V9-R, V11 and a new release."""
import argparse,json,sys,os,hashlib,time,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
R=D.parents[1]
W=R/'v11' if (R/'v11').exists() else R.parent/'lab4-v11'
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
rules=['balanced','delivery','patient']
TAGS={9:R/'base',11:W/'src',12:R/'src'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def source(v):
    src=TAGS[v]
    p=src/'oj.zip' if v==9 else src.parent/'oj.zip'
    with zipfile.ZipFile(p)as z:
        for k in z.namelist():assert z.read(k)==(src/k).read_bytes()
    return sha(p)
def enter(v):
    sys.path[:0]=[str(TAGS[v]),str(R/'src')]
def maps():return json.loads((R/'public-maps.json').read_bytes())
def actor(name,m,seeds,i):
    from policy_lib import greedy
    if name in rules:
        g=[np.random.default_rng(s) for s in seeds]
        def act(obs):return [greedy(o,i,r,name) for o,r in zip(obs,g)]
        return act
    from fixed import Fixed
    return Fixed(name,m,seeds,i).act_batch
def run(job):
    v,m,name,n,seed=job
    enter(v)
    from core import kitchen
    from dynamics import initial,encode,decode,step
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).resolve().parent==TAGS[v]
    start=time.perf_counter()
    a=Agent(TAGS[v])
    spec=maps()[m]
    k=kitchen(initial(spec,0))
    out=[]
    for i in (0,1):
        seeds=[seed+m*100+j for j in range(n)]
        a.reset([s+1+i for s in seeds],i)
        b=actor(name,m,[s+2-i for s in seeds],1-i)
        obs=[initial(spec,s) for s in seeds]
        for x in obs[1::2]:x['players'].reverse()
        z=[encode(k,x) for x in obs]
        count=[0]*n; stall=[0]*n; feed=[0]*n; served=[0]*n; idle=[0]*n
        for t in range(400):
            us=a.act_batch(obs);other=b(obs)
            if i:us,other=other,us
            for j in range(n):
                state=z[j];z[j],r=step(k,state,us[j],other[j])
                count[j]+=r
                if state[3-i]==3 and sum(state[4])>sum(z[j][4]) and z[j][3-i]==1:feed[j]+=1
                if state[3-i]==9 and r:served[j]+=1
                if z[j]==state:stall[j]+=1
                if z[j][1-i]==state[1-i] and z[j][3-i]==state[3-i]:idle[j]+=1
                obs[j]=decode(k,z[j],t+1)
        out.append(dict(role=i,orders=count,exact_repeats=stall,no_peer_change=idle,peer_deliveries=served))
    print(v,m,name,[sum(x['orders'])for x in out],round(time.perf_counter()-start,2),flush=True)
    return dict(v=v,idx=m,peer=name,seed=seed,n=n,rows=out)
def dispatch(c):
    for v in c.versions:
        sig=source(v)
        jobs=[(v,m,p,c.n,c.seed)for m in c.maps for p in c.names]
        rows=[]
        with ProcessPoolExecutor(c.workers) as pool:
            for item in pool.map(run,jobs):rows.append(item)
        assert source(v)==sig
        save(D/f'{c.tag}_v{v}.json',dict(archive=sig,script=sha(Path(__file__)),config=vars(c),data=rows))
    stats(c.tag,c.versions)
def stats(tag,versions):
    values={}
    for v in versions:
        data=json.loads((D/f'{tag}_v{v}.json').read_bytes())
        for r in data['data']:
            for a in r['rows']:
                for j,k in enumerate(a['orders']):
                    key=(r['idx'],r['peer'],a['role'],j)
                    values.setdefault(key,[]).append(k)
    assert all(len(v)==len(versions)for v in values.values())
    out={}
    for attr in [None,0,1,2]:
        for label in ['total'] if attr==None else sorted(set(k[attr]for k in values)):
            name='all' if attr==None else ['map','partner','role'][attr]+' '+str(label)
            pairs=np.array([x for k,x in values.items()if attr==None or k[attr]==label])
            d=pairs[:,1]-pairs[:,0]
            out[name]=dict(n=len(d),sums=pairs.sum(0).tolist(),wins=int((d>0).sum()),losses=int((d<0).sum()),net=int(d.sum()))
            print(name,out[name])
    save(D/f'{tag}_summary.json',dict(versions=versions,stats=out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',nargs='+',type=int,default=[3,7,9,1])
    p.add_argument('--versions',nargs='+',type=int,default=[9,11])
    p.add_argument('--names',nargs='+',default=rules)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--seed',type=int,default=6540380)
    p.add_argument('--workers',type=int,default=4)
    c=p.parse_args()
    dispatch(c)

