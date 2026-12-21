"""Train the independent pool on ten public layouts.

From the root of the reproduction kit:
    python -B build/zoo6/train6.py
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partner6 import CONFIG, HERE, ROOT, kitchen, encode, encode_menu, distribution, np, forward
from core import Controller, choose
from cross import predict
from dynamics import initial, decode, step
from concurrent.futures import ProcessPoolExecutor
import json, hashlib, time, argparse


def collect(cfg):
    specs = json.loads((ROOT/'public-maps.json').read_bytes())
    with np.load(ROOT/'src/model.npz') as source:
        model = dict(source)
    count = len(specs)*cfg['episodes']*800
    x = np.empty((count,118),'f')
    menu = np.empty((count,22),'i1')
    labels = np.empty(count,'i1')
    log = []
    n = 0
    for idx, spec in enumerate(specs):
        for j in range(cfg['episodes']):
            seed = cfg['seed'] + idx*1000 + j
            start = initial(spec, seed)
            if j%2:
                start["players"].reverse()
            k = kitchen(start)
            z = encode(k,start)
            opt = choose(k.vector,model)
            agent = Controller(opt, True, True, seed)
            rng = np.random.default_rng(seed)
            # For hold only, some demonstrations use an option-based teacher.
            label_opt = cfg['teacher']=='option' or (cfg['teacher']=='patient+option' and j%5==4)
            style = 1 if cfg['teacher']=='delivery' else 2
            # For a subset, one player actually executes another policy. We still
            # collect counterfactual labels for BOTH roles on each observed state.
            other = j%4-2 if j%4>=2 else -1
            total = 0
            for t in range(400):
                if label_opt:
                    acts = agent.pair(decode(k,z,t))
                else:
                    acts = [predict(k,z,i,style) for i in (0,1)]
                for i in (0,1):
                    x[n],menu[n] = encode_menu(k,z,i,t,cfg['nav'])
                    labels[n] = acts[i]
                    n += 1
                if other>=0:
                    if label_opt:
                        acts[other] = predict(k,z,other,j%3)
                    else:
                        acts[other] = agent.pair(decode(k,z,t))[other]
                for i in (0,1):
                    if rng.random() < cfg['exploration']:
                        acts[i] = int(rng.integers(6))
                z,r = step(k,z,*acts)
                total += r
            log.append(dict(map=spec["id"],seed=seed,swap=bool(j%2),option=opt,
                            teacher='option' if label_opt else ['balanced','delivery','patient'][style],
                            other=other,other_style=['balanced','delivery','patient'][j%3] if label_opt else 'option',
                            steps=400,orders=total))
        print(cfg['teacher'],spec['id'],n,flush=True)
    assert n==len(x)
    return x,menu,labels,log


def train(x,menu,labels,cfg):
    # Minimize negative log sum of probability on primitives that realize
    # the observed action, without access to the teacher's intended primitive.
    rng = np.random.default_rng(cfg['seed']+3950010)
    sizes = [x.shape[1]]+cfg["width"]+[menu.shape[1]]
    w=[]
    for a,b in zip(sizes,sizes[1:]):
        w.extend([rng.normal(0,np.sqrt(2/a),(a,b)).astype("f"), np.zeros(b,'f')])
    m=[np.zeros_like(v) for v in w]
    v=[np.zeros_like(v) for v in w]
    steps=0
    trace=[]
    for epoch in range(cfg['epochs']):
        ids = rng.permutation(len(x))
        rate = .0027*(1-.85*epoch/cfg['epochs'])
        nll = 0.
        hits = 0
        for start in range(0,len(ids),512):
            ix = ids[start:start+512]
            a,mm,y = x[ix],menu[ix],labels[ix]
            u,g,logits=forward(a,w)
            p=distribution(logits,mm)
            hits+=int((mm[np.arange(len(ix)),p.argmax(1)]==y).sum())
            matched=p*(mm==y[:,None])
            lk=matched.sum(axis=1,keepdims=True)
            nll-=float(np.log(np.maximum(lk,1.e-20)).sum())
            dl=(p-matched/np.maximum(lk,1.e-20))/len(ix)
            dg=(dl@w[4].T)*(g>0)
            du=(dg@w[2].T)*(u>0)
            grads=[a.T@du,du.sum(0),u.T@dg,dg.sum(0),g.T@dl,dl.sum(0)]
            steps+=1
            for arr,dm,dv,grad in zip(w,m,v,grads,strict=True):
                dm*=.9
                dm+=.1*grad
                dv*=.999
                dv+=.001*grad*grad
                arr-= rate*np.sqrt(1-.999**steps)/(1-.9**steps)*dm/(np.sqrt(dv)+1.e-8)
        trace.append(dict(epoch=epoch+1, nll=nll/len(x),greedy_task_action_accuracy=hits/len(x)))
        print(cfg['teacher'], trace[-1], flush=True)
    return w,trace


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(name):
    cfg = CONFIG[name]
    start=time.perf_counter()
    x,menu,y,records=collect(cfg)
    gathered=time.perf_counter()
    w,trace=train(x,menu,y,cfg)
    trained=time.perf_counter()
    assert all(np.isfinite(arr).all() for arr in w)
    out=HERE/(name+'.npz')
    np.savez(out,**{f'w{i}':arr for i,arr in enumerate(w)})
    files = [ROOT/p for p in ['public-maps.json','src/model.npz','src/cross.py','src/core.py',
                              'src/dynamics.py','src/neural_partner.py']]
    files += [Path(__file__).resolve(),HERE/'partner6.py',out]
    info=dict(name=name,config=cfg,inputs=x.shape[1],tasks=menu.shape[1],examples=len(y),
              episodes=records, joint_steps=len(y)//2,orders=sum(r['orders'] for r in records),
              collection_seconds=gathered-start,training_seconds=trained-gathered,trace=trace,
              sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
              dataset_sha256=hashlib.sha256(x.tobytes()+menu.tobytes()+y.tobytes()).hexdigest())
    (HERE/(name+'.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    return name,info['joint_steps'],info['orders'],trace[-1],trained-start


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--names",nargs="+",choices=CONFIG, default=list(CONFIG))
    parser.add_argument("--workers",type=int,default=3,choices=(1,2,3))
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(fit,args.names):
            print(result,flush=True)
