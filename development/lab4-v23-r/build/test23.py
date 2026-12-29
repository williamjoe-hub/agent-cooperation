from agents23 import *

import numpy as np
def method(e,obs):
    if Episode.skip:e.active=False
    m=Episode.grade
    if not e.active and m:
        return ctrl.choose(e,obs,BASE,Episode.extra,m)
    return BASE(e,obs)
Episode.act=method
import adapt23 as ctrl
def data(m,c):
    books={}
    for tag in c.files:
        typ=dict(bring=0,cool=0,actor=2,macro=1,motion=3).get(tag,0)
        if tag=='native':
            with np.load(c.native,allow_pickle=False)as f:pass
            continue
        f=P22/'build/train'/f'{tag}{m}_{typ}.data'
        if tag in ('robust','long','lock','slim'):
            f=D/'train'/f'{tag}{m}_{2 if tag=="robust"else 0}.data'
            if not f.is_file():raise FileNotFoundError(f)
        if not f.exists():continue
        x=np.fromfile(f,dtype='u8,u4,u4')
        books[tag]=(np.ascontiguousarray(x['f0']),x['f1'].astype('u1'))
    with np.load(D/'train'/f'witness{m}.npz')as f:
        oracle=f['keys'],f['prob']
    with np.load(D/(c.prefix+'.npz'))as a:net=tuple(a.values())
    return int(m),net,oracle,books
def run(job):
    m,name,c=job
    spec=layout(m);k=kitchen(initial(spec,1))
    a=Agent(R/'base')
    Episode.skip=c.stress=='skip'
    Episode.kind=c.group
    Episode.extra=data(m,c)
    st=time.perf_counter()
    rows=[]
    for mode in c.modes:
        Episode.grade=mode
        Episode.variant=c.delay
        rec=[]
        for i in c.roles:
            s=c.seed+sum(ord(t)for t in m)*5911
            seeds=[s+j for j in range(c.n)]
            a.reset([v+i+101 for v in seeds],i)
            b=actor(name,m,[v+102-i for v in seeds],1-i)
            obs=[initial(spec,u) for u in seeds]
            for o in obs[1::2]:o['players'].reverse()
            z=[encode(k,o)for o in obs]
            logs=[[0]*11 for o in obs]
            traces=[[]for o in obs]
            for t in range(400):
                actions=a.act_batch(obs);others=b.act_batch(obs)
                if i:actions,others=others,actions
                for j,x in enumerate(z):
                    u,v=actions[j],others[j]
                    y,d=step(k,x,u,v)
                    log=logs[j]
                    log[0]+=d
                    log[1]+=int(y==x)
                    log[2]+=int(min(x[4])==0)
                    log[3]+=int(y[0]!=k.moves[x[0]][u]or y[1]!=k.moves[x[1]][v])
                    log[4]+=int(x[3-i]==3 and y[3-i]==1 and y[5]==x[5])
                    log[5]+=int(x[3-i]==5 and y[3-i]==9)
                    log[6]+=int(x[3-i]==9 and d)
                    log[7]+=int(x[2+i]==9)
                    log[8]+=int(x[2+i]==5)
                    log[9]+=int(y[3-i]!=x[3-i])
                    log[10]=getattr(getattr(a.sessions[j],'det23',None),'decisions',0)
                    if c.trace:traces[j].append(x+(u,v,d))
                    z[j]=y
                    obs[j]=decode(k,y,t+1)
            rec+=logs
            if c.trace:save(D/'tmp'/f'{c.tag}-{m}-{name}-{mode}-{i}.json',traces)
        rows.append(rec)
    out=dict(m=m,p=name,a=rows,sec=time.perf_counter()-st)
    save(D/'tmp'/f'{c.tag}-{m}-{name}.json',out)
    print(m,name,[sum(r[0]for r in rs)for rs in rows],round(out['sec'],2),flush=True)
    return out
def printout(rows,modes):
    print('modes',modes)
    for key in ('total','m','p'):
        for k in (['total']if key=='total'else sorted({x[key] for x in rows})):
            a=np.concatenate([np.array(x['a'])for x in rows if key=='total' or x[key]==k],axis=1)
            d=a[:,:,0]-a[0,:,0]
            print(k,a.shape[1],a[0,:,0].sum(),d.sum(1)[1:],'zeros',(a[:,:,0]==0).sum(1),'diffready',np.round(a[:,:,2].mean(1),1),'touch',np.round(a[:,:,10].mean(1),1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',type=int,default=0)
    p.add_argument('--files',nargs='+',default=['-']);p.add_argument('--prefix',default='model');p.add_argument('--stress',default='')
    p.add_argument('--delay',type=int,default=0)
    p.add_argument('tag');p.add_argument('--maps',nargs='+',default=['1','4','5','6','7','9'])
    p.add_argument('--names',nargs='+',default=['team','neural','spark','oak'])
    p.add_argument('--n',type=int,default=2);p.add_argument('--seed',type=int,default=8573188)
    p.add_argument('--workers',type=int,default=5);p.add_argument('--roles',type=int,nargs='+',default=[0,1])
    p.add_argument('--modes',type=int,nargs='+',default=[0]);p.add_argument('--trace',action='store_true')
    p.add_argument('--stats',action='store_true')
    c=p.parse_args()
    if c.stats:
        x=read(D/(c.tag+'.json'));printout(x['rows'],x['config']['modes'])
    else:
        (D/'tmp').mkdir(exist_ok=True)
        with ProcessPoolExecutor(c.workers)as pool:
            jobs=[(m,p,c)for p in c.names for m in c.maps]
            rows=list(pool.map(run,jobs))
        files={p.name:sha(p)for p in [D/'adapt23.py',D/'test23.py',D/'agents23.py']}
        save(D/(c.tag+'.json'),dict(config=vars(c),files=files,base=freeze(R/'base'),rows=rows))
        printout(rows,c.modes)






