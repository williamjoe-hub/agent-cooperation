"""Generate recognition data using our frozen training proxies and simulated interactions."""
from spot29 import *
from student26 import SUB
from core import kitchen
from dynamics import initial,step,decode,encode
from neural_partner import Neural
from track25 import Track
from waves26 import Coast,TIMES
from tell26 import Tell,TIMES as WALL
from tempo29 import Pace
from types import SimpleNamespace
DATA=BUILD/'habits'
TICKS=(9,11,14,21,29,41,53,68,86,108)
def imitate(n,style,temps,seed,i):
    v,t=n
    with np.load(SUB/str(v)/('net%d.npz'%t),allow_pickle=False)as z:
        model=Neural.__new__(Neural)
        model.weights=[z[k]for k in 'AaBbCc']
    model.temperature=temps;model.noise=style
    model.reset([seed],i)
    return model
def collect(m,x,role):
    k=kitchen(initial(terrain(m),17))
    w=Track();base=Tell()if k.bridge else Coast()
    extra=Pace()
    states=[]
    for t,(z,u,enabled)in enumerate(x):
        w.observe(k,z,role,t)
        if k.bridge:base.update(k,z,role,t,w)
        else:base.watch(k,z,role,t,w,BASE/'src'/'coast26_moves.npz')
        extra.observe(k,z,role,t,w)
        if t in (WALL[:10] if k.bridge else TICKS):
            row=extra.vector(k,z,role,t,w,base)
            old=base.infer(k,z,role,t,w,BASE/'src/inlet26_tell.npz') if k.bridge else base.posterior(k,z,role,t,w,BASE/'src/coast26_class.npz')
            states.append((t,row,[*old,min(w.bad),max(w.ll),w.strong(6),w.dry,w.still,w.moved,w.nochange,w.jams,w.fed,w.sold,enabled]))
        w.last=int(u)
    return states
def train(r,n):
    m,table=getroster('train',r)
    spec=terrain(m)
    k=kitchen(initial(spec,17));own=[]
    bench25.file=locator
    teams=table['ppo'];assert len(teams)==4
    records=[];sources=dict()
    for match in range(n):
        seed=8329651+1543*r+match*3571
        style=(match+r)%4
        i=(match//4+r)%2
        j=i^1
        noise=(.025,.05,.081,.018,.06)[(r+match//4)%5]
        temp=(.88,.69,1.08,.96,.81)[(r//4+match//4)%5]
        def make(kind,offset,s,side):
            if kind==0:return bench25.Local(bench25.RULES[(offset+r+side)%3],m,[s],side)
            if kind==1:
                a=(offset*11+r+side*3)%6;ep=(8,15,24)[(offset//2+r)%3]
                f=SUB/str(a)/f'net{ep}.npz';sources[f.relative_to(TOP).as_posix()]=sha(f)
                return imitate((a,ep),noise,temp,s,side)
            name=teams[(kind-2)*2+((offset//2+r+side)%2)]
            f=locator(m,name);sources[f.relative_to(TOP).as_posix()]=sha(f)
            return bench25.Local(name,m,[s],side)
        ally=make(style,match//4,seed+41,j)
        us=make((r+match//4)%3,(match//4)*5+8,seed+47,i)
        ob=initial(spec,seed)
        if (match//8+r)%2:ob['players'].reverse()
        z=encode(k,ob)
        actors=[]
        stop=WALL[9] if k.bridge else TICKS[-1]
        for t in range(stop+1):
            a=us.act_batch([ob])[0]
            u=ally.act_batch([ob])[0]
            actors.append((z,int(a),int(t>4)))
            z,_=step(k,z,*((u,a)if i else(a,u)))
            ob=decode(k,z,t+1)
        for t,x,p in collect(m,actors,i):records.append((style,i,match,t,x,p))
    return records,sources
def replay(r):
    m,_=getroster('dev',r)
    spec=terrain(m);k=kitchen(initial(spec,17))
    out=[];sources={}
    for f in sorted((WORK/'studies/dev/gale').glob(f'{r}-*.json')):
        meta=read(f);name=meta['name']
        typ=0 if name in bench25.RULES else 1 if name in BC else 2 if int(name[2:])<64 else 3
        sources[f.name]=sha(f)
        a=np.load(f.with_suffix('.npz'))['tr']
        for i,block in enumerate(a):
            for l,row in enumerate(block):
                v,w=map(int,row[0,:2])
                z=((w,v)if i else (v,w))+(1,1,(23,)*len(k.pots),())
                states=[]
                for t in range((WALL[9] if k.bridge else TICKS[-1])+1):
                    assert z[i]==row[t,0]
                    a,d=map(int,row[t,6:8])
                    states.append((z,a,int(t and not row[t-1,18])))
                    z=step(k,z,*((d,a)if i else(a,d)))[0]
                for t,x,u in collect(m,states,i):
                    out.append((typ,i,len(sources)*100+l,t,x,u))
    return out,sources
def work(args):
    pool=args.pool
    bench25.file=locator
    root=DATA/pool;root.mkdir(exist_ok=True,parents=True)
    budget(3020)
    for r in range(args.offset,160 if pool=='train'else 40,args.mod):
        dest=root/f'{r}.npz'
        if dest.exists():continue
        start=time.perf_counter()
        m,_=getroster(pool,r)
        if available()<2380:budget(2500)
        records,provenance=train(r,args.n)if pool=='train'else replay(r)
        g,i,a,t,x,orig=map(np.asarray,zip(*records))
        np.savez_compressed(dest,x=x.astype('f'),g=g.astype('i'),i=i.astype('i'),ep=a,t=t,orig=orig.astype('f'),m=m,
                sources=json.dumps(provenance),code=sha(BUILD/'tempo29.py'),runner=sha(Path(__file__)))
        print(pool,r,m,len(g),len(x[0]),round(time.perf_counter()-start,2),flush=True)
        retire(BASE/'src')
if __name__=='__main__':
    ar=argparse.ArgumentParser()
    ar.add_argument('pool',choices=['train','dev']);ar.add_argument('--n',type=int,default=32)
    ar.add_argument('--mod',type=int,default=1);ar.add_argument('--offset',type=int,default=0)
    work(ar.parse_args())

