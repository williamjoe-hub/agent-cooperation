"""Development simulator. Shared starts, paired partner randomness, separated roles."""
from lab16 import *
sys.path.insert(0,str(R/"base"))
import argparse,collections
from core import kitchen
from dynamics import initial,encode,decode,step
from submission import Agent,Episode
import memory16
BASE=Episode.act
from trial16 import follow as hybrid
def method(e,obs):
    if not e.active and e.grade:
        if 60<e.grade<70:
            from request16 import signal
            return signal(e,obs,e.grade-60,BASE)
        if 50<e.grade<60:
            from share16 import relay
            return relay(e,obs,e.grade-50,BASE)
        if 30<e.grade<40:
            from hatch16 import signal
            return signal(e,obs,e.grade-30,BASE)
        return hybrid(e,obs,e.grade,Episode.params,BASE)
    return BASE(e,obs)
Episode.act=method
def actor(name,m,s,r):
    if name in ('trial1','trial2','trial3','trial4','prior'):
        sys.path.insert(0,str(P12/'build/drift12'))
        import fixed
        fixed.D=P15/'build/validation' if name=='prior' else P15/'build/validation'/name
        return fixed.Fixed('adjusted',int(m),s,r)
    if name in ('epoch','wider','inverse','tilt','fitted'):
        sys.path.insert(0,str(P12/'build/drift12'))
        import fixed
        fixed.D=P14/'build/validation' / ('group1' if name in ('epoch','wider','fitted')else 'group2')
        return fixed.Fixed(dict(epoch='adjusted',wider='broad',inverse='adjusted',tilt='decisive',fitted='fixed')[name],int(m),s,r)
    if name in ('other','hot','cool','newpg'):
        sys.path.insert(0,str(P12/'build/drift12'))
        import fixed
        fixed.D=P13/'build/validation'
        return fixed.Fixed(dict(other='fixed',hot='broad',cool='decisive',newpg='adjusted')[name],int(m),s,r)
    if name=='updated':
        path=P12/'build/drift12'
        sys.path.insert(0,str(path))
        import fixed
        fixed.D=P13/'build/independent'
        return fixed.Fixed('adjusted',int(m),s,r)
    if name in ('fixed','adjusted','broad','decisive','holdout','frozen'):
        path=P12/'build/drift12'
        sys.path.insert(0,str(path))
        import fixed
        fixed.D=path/'holdout' if name in ('holdout','frozen') else path
        return fixed.Fixed(dict(holdout='adjusted',frozen='fixed').get(name,name),int(m),s,r)
    p=panel(name)
    p.reset(s,r)
    return p
def layout(m):return public()[int(m)] if m.isdigit() else generate(dict(r='ring',b='bottleneck',m='multiroom',o='open',h='handoff')[m[0]],int(m[1:]))
def run(job):
    m,name,c=job
    spec=layout(m);k=kitchen(initial(spec,1))
    a=Agent(R/'base')
    st=time.perf_counter()
    rows=[]
    for mode in c.modes:
        Episode.grade=mode
        Episode.variant=c.delay
        if mode:
            label=m if m.isdigit()else spec['family']
            def load(file):
                if file=='-':return
                return memory16.weights(np.fromfile(D/'train'/(file.replace('#',label)+'.raw'),'f'))
            Episode.params=tuple(map(load,c.files))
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
                    log[10]=getattr(getattr(a.sessions[j],'rec16',None),'decisions',0)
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
    p.add_argument('--files',nargs='+',default=['joint#-4200','event#-4000']);p.add_argument('--prefix',default='deep#-4200');p.add_argument('--stress',default='')
    p.add_argument('--delay',type=int,default=0)
    p.add_argument('tag');p.add_argument('--maps',nargs='+',default=['1','4','5','6','7','9'])
    p.add_argument('--names',nargs='+',default=['team','neural','spark','oak'])
    p.add_argument('--n',type=int,default=2);p.add_argument('--seed',type=int,default=2158831)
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
        files={p.name:sha(p)for p in [D/'trial16.py',D/'test16.py',D/'event16.py'] if p.exists()}
        save(D/(c.tag+'.json'),dict(config=vars(c),files=files,base=freeze(R/'base'),rows=rows))
        printout(rows,c.modes)




