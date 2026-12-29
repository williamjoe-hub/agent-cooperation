"""Methods shared by compact development runs and separate held-out tests."""
from pathlib import Path
import sys,os,time,hashlib,json,zipfile,importlib.util
from concurrent.futures import ProcessPoolExecutor
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]='1'
D=Path(__file__).resolve().parent
R=D.parent
W=R/'v8' if (R/'v8').is_dir() else R.parent/'lab4-v8'
V=W/'v7/v6' if (W/'v7').exists() else R.parent/'lab4-v7/v6'
Z=V/'build/zoo6'
sys.path.extend(map(str,[R/'src',Z,V/'src']))
import numpy as np
from arena.maps import generate,FAMILIES
def read(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def public():return [dict(m,split='public') for m in read(R/'public-maps.json')]
def devpeer(name):
    from partner6 import Partner
    from neural_partner import Neural
    if name in ('rush','hold','team'):return Partner(name)
    if name=='neural':return Neural(V)
    return frozen(name,W/'build' if name in ('early','flex','plain') else W/'build/repeat')
def frozen(name,parent):
    from partner6 import Partner
    from neural_partner import Neural
    p=parent/(name+'.npz')
    meta=read(parent/(name+'.json'))
    assert sha(p)==meta['weights']
    cfg=meta['config']
    if name in ('direct','plain','drift'):return Neural(p,cfg['temperature'],cfg['noise'])
    b=Partner.__new__(Partner)
    b.name=name;b.cfg=cfg
    with np.load(p,allow_pickle=False) as a:b.w=[a[f'w{i}'] for i in range(6)]
    return b
def freeze(src):
    file=src/'oj.zip' if src.name=='base' else src.parent/'oj.zip'
    with zipfile.ZipFile(file) as z:assert all((src/n).read_bytes()==z.read(n) for n in z.namelist())
    return sha(file)
def layouts():
    return public()+[dict(generate(f,s),split='new') for f in FAMILIES for s in [9493361,9493362]]
def peer(name):
    if name in ('drift','cargo','coop'):return frozen(name,D)
    return devpeer(name)


def train(n):
    import train6
    from core import kitchen,Controller
    from cross import predict
    from dynamics import initial,encode,decode,step
    from neural_partner import feature,fit
    begin=time.perf_counter()
    seed=1012197+n*7351
    name=['cargo','coop','drift'][n]
    maps=public()+[generate(f,s) for s in (7791246,7791247) for f in FAMILIES]
    assert not {tuple(m['grid']) for m in maps}.intersection(tuple(m['grid']) for m in layouts()[10:])
    samples=len(maps)*10*800
    X=np.zeros((samples,151 if n==2 else 118),'f')
    M=np.zeros((samples,22),'i1')
    y=np.zeros(samples,'i')
    j=0
    rec=[]
    cfg=dict(teacher=name,seed=seed,width=[[92,48],[80,56],[80,48]][n],epochs=[16,17,20][n],nav='distance' if n==0 else 'pose',noise=[.031,.045,.041][n],temperature=[.92,.88,.96][n])
    for idx,m in enumerate(maps):
        for e in range(10):
            s=seed+idx*500+e
            rng=np.random.default_rng(s)
            o=initial(m,s)
            if e%2:o['players'].reverse()
            k=kitchen(o);z=encode(k,o)
            option=[4,5,2,2,2,3,1,3,0,4][e]
            ctrl=Controller(option,True,n!=2 or e%5!=0,s)
            target= (e<3 if n==0 else (e<9 if n==1 else True))
            orders=0
            for t in range(400):
                pref=ctrl.pair(decode(k,z,t))
                alt=[predict(k,z,i,(e+1)%3) for i in (0,1)]
                label=pref if target else alt
                acts=label.copy()
                for i in (0,1):
                    if n==2:X[j]=feature(k,z,i,t)
                    else:X[j],M[j]=train6.encode_menu(k,z,i,t,cfg['nav'])
                    y[j]=label[i]
                    j+=1
                    if e%4==i:acts[i]=(alt if target else pref)[i]
                    if rng.random()<.103:acts[i]=int(rng.integers(6))
                z,r=step(k,z,*acts)
                orders+=r
            rec.append((m['id'],s,orders))
    assert j==samples
    if n==2:w,trace=fit(X,y,seed,cfg['epochs'])
    else:w,trace=train6.train(X,M,y,cfg)
    path=D/(name+'.npz')
    np.savez(path,**{f'w{i}':a for i,a in enumerate(w)})
    save(D/(name+'.json'),dict(name=name,config=cfg,weights=sha(path),samples=samples,trace=trace,episodes=rec,seconds=time.perf_counter()-begin))
    return name,sha(path)
if __name__=='__main__':
    assert len({tuple(m['grid']) for m in layouts()})==20
    with ProcessPoolExecutor(3) as pool:
        for v in pool.map(train,range(3)):print(v,flush=True)
    save(D/'design.json',dict(training=sha(Path(__file__)),maps=layouts(),partners={k:sha(D/(k+'.npz')) for k in ['cargo','coop','drift']},base=freeze(R/'base')))
