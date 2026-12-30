"""Independent trajectory replay of local policy improvements."""
from turnoutsample30 import *
from marketfit30 import model_read
from tidescore30 import samples
def run(cfg):
    m=cfg.m
    budget(cfg.guard)
    team,ids,u,hz,base,groups=samples(m,cfg.pool,cfg.groups)
    if cfg.limit:
        picks=np.random.default_rng(812965).permutation(len(base))[:cfg.limit]
        ids,u,hz,base,groups=[np.ascontiguousarray(a[picks])for a in (ids,u,hz,base,groups)]
    dll,starts=setup(m,team,team,'marketscreen')
    I,U=c.c_int,c.c_void_p
    dll.screen_residual30.argtypes=[I]+[U]*5+[I]+[U]*4
    dll.screen_residual30.restype=I
    geom=layout(public()[m])[-1]
    teacher,ref=spec(m)
    folder=HOME/'studies'/'market'/('_'.join([str(m),str(cfg.limit)]+cfg.pool+cfg.groups))
    folder.mkdir(exist_ok=True,parents=True)
    stamp=sha(P/f'marketscreen{m}.dll')
    def try_one(title,judge,key,params):
        count=len(base);stamp1=title+'_'+'_'.join(map(str,params))if judge is not None else title
        out=folder/(stamp1+'.npz')
        trace=None
        if out.is_file():
            with np.load(out)as f:
                assert f['stamp']==stamp and f['key']==key and np.array_equal(f['ids'],ids)
                data=f['res']
                if 'trace'in f.files:trace=f['trace']
        if not out.is_file()or cfg.trace and trace is None:
            budget(cfg.reserve)
            ptr=None if judge is None else judge.ctypes.data
            args=np.array(params,'f')
            data=np.empty((count,6),'i2')
            trace=np.zeros((count,400,6),'i2')if cfg.trace else None
            status=dll.screen_residual30(count,geom.ctypes.data,teacher.ctypes.data,ids.ctypes.data,u.ctypes.data,
                         hz.ctypes.data,0 if judge is None else len(judge),ptr,args.ctypes.data,data.ctypes.data,None if trace is None else trace.ctypes.data)
            assert 0<=status<max(10,len(ids)*.2),status
            np.savez_compressed(out,stamp=stamp,key=key,base=base,res=data,ids=ids,groups=groups,**({'trace':trace}if trace is not None else{}))
        return data,trace
    prior,trace=try_one('reference',None,ref,[0]*10)
    native=prior[:,0]
    print('rows',m,len(ids),'orig',base.sum(),'native',native.sum(),'delta',int((native-base).sum()),
               'matches',np.mean(base==native),'flags',np.quantile(ids[:,2],[.15,.5,.9]),flush=True)
    if trace is not None:
        mask=np.arange(400)[None,:]>=ids[:,2:3]
        onset=(hz[:,:,6]!=trace[:,:,0])&mask
        times=np.where(onset, np.arange(400),400).min(1)
        print('decision parity %',round(float(100*np.mean(times>=400)),2),'through 250',np.mean(times>250),'first delta',np.mean(times==ids[:,2]),flush=True)
    for tag in cfg.tags:
        nets=[];stamps=[]
        for t in tag.split('+'):
            name=t.rstrip('0123456789');step=t[len(name):]
            p=HOME/'nets'/name/f'net{step}.npz'
            digest=sha(p);assert read(p.parent/'current.json')['checkpoints'][step]==digest
            nets.append(model_read(p));stamps.append(digest)
        joined=np.stack(nets,0)
        for mode in cfg.mode:
            for threshold in cfg.threshold:
                for blend in cfg.blend:
                    params=[threshold,blend,cfg.positive,cfg.rest,cfg.period,cfg.delay,cfg.finish,mode,cfg.confidence,cfg.effort]
                    batch,steps=try_one(tag,joined,'+'.join(stamps),params)
                    scores=batch[:,0];gap=scores-native
                    print(m,tag,mode,threshold,blend,'D%+d zero%+d replace%.2f jam%.2f'%(gap.sum(),int((scores==0).sum()-(native==0).sum()),batch[:,1].mean(),batch[:,2].mean()),
                      'groups',*(str(g)+'%+d'%gap[groups==g].sum()for g in sorted(set(groups))),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('m',type=int);a.add_argument('tags',nargs='*')
    a.add_argument('--trace',action='store_true')
    for k,v in dict(pool=['chalk','stove','rust'],groups=[],threshold=[.02,.04],blend=[.0],mode=[0]).items():
        a.add_argument('--'+k,default=v,type=type(v[0])if v else str,nargs='+')
    for k,v in dict(guard=2300,reserve=1890,limit=0,positive=1.,rest=.0,period=8,delay=15,finish=393,confidence=.0,effort=.0).items():
        a.add_argument('--'+k,type=type(v),default=v)
    run(a.parse_args())
