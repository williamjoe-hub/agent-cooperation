"""Screen opening interventions on matched development trajectories."""
from turnoutsample30 import spec,setup
from tidescore30 import samples
from setup30 import *
from pierboard30 import layout
import ctypes as ct, argparse,itertools
def choices(m):
    rows=[(0,0,0,200,1,0)]
    if m==0:
        for cap,adaptive,stage in itertools.product([1,2],[0,1,2,4],[0,1,2]):
            rows.append((cap,adaptive,stage,66,24,0))
    elif m==1:
        for start in (9,17,26,42):
            for control,preset in ((1,1),(2,1),(2,0),(1,0)):
                rows.append((control,0,preset,86,start,0))
    elif m==2:
        for delay,width,side in itertools.product([13,17,24],[9,23,54],[1,2,3,4]):
            rows.append((2,0,1,delay+width+32,width,side))
    return rows
def run(c):
    budget(c.guard)
    m=9
    team,meta,u,tr,base,group=samples(m,c.pool,c.groups,mask=None)
    paths=list(team.values());keys=list(team)
    dll,_=setup(m,keys,team,'larder')
    fn=dll.larder30;fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7;fn.restype=ct.c_int
    net,stamp=spec(m)
    g=layout(public()[m])[-1]
    if c.origin:
        prior=np.argmax(tr[:,:,18]==0,axis=1)
        meta[:,2]=np.minimum(meta[:,2],np.maximum(c.origin,prior+1))
    step=choices(c.mode)
    opt=np.array([(c.delay,*row)for row in step],'i')
    out=np.zeros((len(base),len(opt),5),'i2')
    t0=time.perf_counter()
    folder=HOME/'studies/larder';folder.mkdir(exist_ok=True)
    print(c.name,'actors',len(team),'cases',len(base),'options',len(opt),'start',np.mean(meta[:,2]),flush=True)
    for j in range(0,len(base),40):
        budget(c.reserve);n=min(40,len(base)-j)
        val=fn(n,len(opt),*[a.ctypes.data for a in (g,net,tr[j:],meta[j:],u[j:],opt,out[j:])])
        assert val==0,val
        print(c.name,j+n,'elapsed',round(time.perf_counter()-t0,2),flush=True)
    file=folder/(c.name+'.npz')
    np.savez_compressed(file,out=out,group=group,opt=opt,meta=meta,base=base)
    save(file.with_suffix('.json'),dict(source=memo([P/'larder30.cpp',P/'larderscan30.py',P/'larder9.dll']+paths),settings=vars(c),actor=stamp,digest=sha(file)))
    baseline=out[:,0,0]
    print('baseline',baseline.mean(),'replay',int((baseline-base).sum()),'vs real',base.mean())
    for k in np.argsort(-out[:,:,0].sum(0)):
        d=out[:,k,0]-baseline
        print(*opt[k],'on',int((out[:,k,2]>0).sum()),'gain',int(d.sum()),'by',*[f'{j}:{int(d[group==j].sum())}'for j in sorted(set(group))],
             'progress',round(float(np.sum(out[:,k,1]-out[:,0,1]))/96,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name');a.add_argument('--groups',nargs='+',default=['ppo','mid']);a.add_argument('--pool',nargs='+',default=['chalk'])
    for k,v in dict(delay=14,mode=0,origin=0,reserve=1900,guard=2610).items():a.add_argument('--'+k,type=int,default=v)
    run(a.parse_args())

