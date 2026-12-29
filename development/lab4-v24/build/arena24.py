"""Training starts and episode-local opponent analysis. Rows never share policy state."""
from lab24 import *
import argparse,gc
from core import kitchen
from dynamics import initial,encode,decode,step
from submission import Agent,Episode
assert Path(sys.modules['submission'].__file__).resolve().parent==R/'base'
baseact=Episode.act
players={}
def policy():
    if 'a' not in players:players['a']=Agent(R/'base')
    return players['a']
def bench(m,name,n,seed,track=False,pre=None):
    a=policy()
    data=public()[m];k=kitchen(initial(data,1))
    games=[];clocks=[]
    rec=np.zeros((2,n,400,13),'u4') if track else None
    for i in range(2):
        ss=[seed+10739*c+767*m for c in range(n)]
        obs=[initial(data,s)for s in ss]
        for v in obs[1::2]:v['players'].reverse()
        a.reset([s+1+i for s in ss],i)
        b=opponent(name,m,[s+2-i for s in ss],1-i)
        z=[encode(k,x)for x in obs];vals=[0]*n
        begin=time.perf_counter()
        for t in range(400):
            act=a.act_batch(obs)
            others=b.act_batch(obs)
            for j,(x,u,v)in enumerate(zip(z,act,others)):
                y,r=step(k,x,*((v,u) if i else (u,v)))
                vals[j]+=r
                if track:
                    items=sum((f+128*(h==5))<<(j*8)for j,(f,h)in enumerate(x[5][:4]))
                    rec[i,j,t,:]=[x[i],x[1-i],x[i+2],x[3-i],x[4][0],x[4][1]if len(x[4])==2 else 23,
                            items,len(x[5])+10*any(h==9 for f,h in x[5]),u,v,r,int(a.sessions[j].active),getattr(a.sessions[j],'changes24',0)]
                z[j]=y;obs[j]=decode(k,y,t+1)
        clocks.append(round(time.perf_counter()-begin,4))
        games.append(vals)
    return dict(m=m,name=name,n=n,seed=seed,steps=n*800,time=clocks,orders=games),rec
def run(job):
    m,n,seed,group,name,prefix=job
    folder=D/'records'/prefix;folder.mkdir(exist_ok=True,parents=True)
    p=folder/f'{m}_{name}.json'
    if p.exists():
        d=read(p)
        if (d['n'],d['seed'],d['script'])==(n,seed,sha(__file__)) and p.with_suffix('.npz').is_file():return d
    data,rec=bench(m,name,n,seed,True)
    np.savez_compressed(p.with_suffix('.npz'),z=rec)
    data.update(group=group,archive=ANCHOR,script=sha(__file__),trajectory=sha(p.with_suffix('.npz')))
    save(p,data)
    print(m,name,[sum(r)for r in data['orders']],round(sum(data['time']),1),flush=True)
    gc.collect()
    return data
def jobs(maps,n,seed,prefix,groups=None):
    return [(m,n,seed,g,name,prefix) for m in maps for g,peers in table(m).items()if groups is None or g in groups for name in peers]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--n',type=int,default=7)
    p.add_argument('--seed',type=int,default=56814624)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--prefix',default='base')
    p.add_argument('--groups',nargs='+')
    c=p.parse_args()
    assert sha(R/'base/oj.zip')==ANCHOR
    todo=jobs(c.maps,c.n,c.seed,c.prefix,c.groups)
    if c.workers<=1:rows=list(map(run,todo))
    else:
        with ProcessPoolExecutor(c.workers,max_tasks_per_child=20)as pool:rows=list(pool.map(run,todo))
    for m in c.maps:
        print(m,{g:round(float(np.mean([r['orders']for r in rows if r['group']==g and r['m']==m])),3) for g in ('rule','bc','pg')if not c.groups or g in c.groups})

