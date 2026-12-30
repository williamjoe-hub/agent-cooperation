"""Screen the policy against new peers in a full-episode local rollout."""
from turnoutsample30 import *
from splicefit30 import model_read
from tidescore30 import samples
import itertools
def run(cfg):
    m=cfg.m;budget(cfg.guard)
    team,ids,u,hz,base,groups=samples(m,cfg.pool,cfg.groups)
    if cfg.limit:
        picks=np.random.default_rng(88293).permutation(len(ids))[:cfg.limit]
        ids,u,hz,base,groups=[np.ascontiguousarray(x[picks])for x in (ids,u,hz,base,groups)]
    dll,starts=setup(m,team,team,'splicescreen')
    I,U=c.c_int,c.c_void_p
    dll.splice_screen30.argtypes=[I]+[U]*5+[I]+[U]*4
    dll.splice_screen30.restype=I
    geo=layout(public()[m])[-1]
    teacher,ref=spec(m)
    folder=HOME/'studies'/'splice'/('_'.join([str(m),str(cfg.limit)]+cfg.pool+cfg.groups))
    folder.mkdir(exist_ok=True,parents=True)
    stamp=sha(P/f'splicescreen{m}.dll')
    def replay(tag,net,key,params):
        n=len(base);f=folder/(tag+'_'+'_'.join(map(str,params))+'.npz')
        view=None
        if f.exists():
            with np.load(f)as z:
                assert z['stamp']==stamp and z['key']==key and np.array_equal(z['ids'],ids)
                res=z['result']
                if 'trace'in z:view=z['trace']
        if not f.exists()or cfg.trace and view is None:
            budget(cfg.reserve)
            res=np.zeros((n,6),'i2');args=np.array(params,'f')
            if cfg.trace:view=np.zeros((n,400,6),'i2')
            status=dll.splice_screen30(n,geo.ctypes.data,teacher.ctypes.data,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,0 if net is None else len(net),
                net.ctypes.data if net is not None else None,args.ctypes.data,res.ctypes.data,view.ctypes.data if view is not None else None)
            assert 0<=status<max(10,n*.25),status
            np.savez_compressed(f,stamp=stamp,key=key,base=base,result=res,ids=ids,groups=groups,**({'trace':view}if view is not None else {}))
        return res,view
    native,trace=replay('ref',None,ref,[0]*8)
    print('reference',m,len(base),round(base.mean(),3),round(native[:,0].mean(),3),'biased',int((native[:,0]-base).sum()),flush=True)
    for tag in cfg.tags:
        paths=[]
        for s in tag.split('+'):
            name=s.rstrip('0123456789');tick=s[len(name):]
            f=HOME/'nets'/name/f'net{tick}.npz'
            assert sha(f)==read(f.parent/'current.json')['checkpoints'][tick]
            paths.append(f)
        model=np.stack([model_read(f) for f in paths]);key=''.join(sha(f)for f in paths)
        for level,mode in itertools.product(cfg.threshold,cfg.mode):
            params=[level,cfg.gap,mode,cfg.period,cfg.until,cfg.opp,cfg.discount,cfg.confidence]
            res,_=replay(tag,model,key,params)
            gain=res[:,0]-native[:,0]
            print(tag,mode,level,'delta %+d'%gain.sum(),'zero %+d'%((res[:,0]==0).sum()-(native[:,0]==0).sum()),
                  'actions',np.round(res[:,1:4].mean(0),2).tolist(),'role',*[int(gain[ids[:,0]==j].sum())for j in range(2)],
                  'groups',*[k+'%+d'%gain[groups==k].sum()for k in sorted(set(groups))],flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('m',type=int);q.add_argument('tags',nargs='*')
    q.add_argument('--trace',action='store_true')
    for key,v in dict(pool=['chalk','stove','rust'],groups=[],threshold=[.02,.04],mode=[0]).items():
        q.add_argument('--'+key,type=type(v[0])if v else str,nargs='+',default=v)
    for key,v in dict(guard=3100,reserve=2450,limit=0,gap=.001,period=8,until=397,opp=.006,discount=.26,confidence=.0).items():
        q.add_argument('--'+key,type=type(v),default=v)
    run(q.parse_args())

