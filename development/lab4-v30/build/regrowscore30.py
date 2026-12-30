"""Matched common-noise intervention screen. No examples used by regrowfit30."""
from regrowfit30 import *
from tidescore30 import samples
import collections
def run(a):
    budget(a.guard)
    m=a.m
    team,meta,u,tr,base,group=samples(m,a.pool,a.groups)
    env=Roll(m,list(team),team)
    index=np.ascontiguousarray(np.c_[meta,tr[:,0,:2]],'i')
    if a.origin:
        lost=np.argmax(tr[:,:,18]==0,axis=1)
        index[:,2]=np.minimum(index[:,2],np.maximum(a.origin,lost+1))
    buckets=np.array(sorted(set(group)))
    root=HOME/'nets'/a.name
    stamp=read(root/'current.json')
    assert stamp['teacher']==env.stamp and stamp['config']['m']==m
    ticks=sorted(map(int,stamp['checkpoints'])) if not a.ticks else a.ticks
    theta=[np.zeros(env.dim)];keys=['raw']
    base_net=np.load(source30(m))
    for t in ticks:
        file=root/f'net{t}.npz'
        assert sha(file)==stamp['checkpoints'][str(t)]
        w=np.load(file)
        part=np.r_[w['b']-base_net['b'],w['c'][:-1]-base_net['c'][:-1]]
        for r in a.strength:
            theta.append(part*r);keys.append(str(t)+'*%g'%r)
    out=[]
    for k in range(0,len(u),24):
        budget(a.reserve)
        out.append(env.call(index[k:k+24],u[k:k+24],np.ones(len(u[k:k+24]),'f'),np.array(theta,'f'),tr[k:k+24]))
    y=np.concatenate(out)
    print(m,'games',len(u),'series',a.name,'steps',env.work,'base diff',int((y[:,0,0]-base).sum()),'disagree',int((y[:,0,0]!=base).sum()),flush=True)
    for j,key in enumerate(keys):
        delta=y[:,j]-y[:,0]
        d=delta[:,0]
        print(key,int(d.sum()),'zero',int((y[:,j,0]==0).sum()-(y[:,0,0]==0).sum()),'parts',*[q+'%+d'%d[group==q].sum()for q in buckets],
             'bumps',int(delta[:,3].sum()),'idle',int(delta[:,4].sum()),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('m',type=int);a.add_argument('name')
    a.add_argument('--ticks',type=int,nargs='+');a.add_argument('--strength',type=float,nargs='+',default=[1.])
    a.add_argument('--pool',nargs='+',default=['chalk']);a.add_argument('--groups',nargs='+',default=['ppo','mid'])
    for k,v in dict(origin=0,guard=2340,reserve=1660).items():a.add_argument('--'+k,type=int,default=v)
    run(a.parse_args())

