"""Independent short/long ring diagnostic under policy stagnation."""
from probe import *
def test(job):
    m,name,n,seed,modes=job
    enter(11)
    import grit12,route12,probe
    prior_actor=probe.actor
    def select(name,m,seeds,i):
        if name in ('balanced','delivery','patient','fixed','adjusted','broad','decisive'):return prior_actor(name,m,seeds,i)
        sys.path.append(str(W/'build'))
        from lab11 import peer
        a=peer(name)
        a.reset(seeds,i)
        return a.act_batch
    probe.actor=select
    from responder import Responder
    if not hasattr(Responder,'original'):Responder.original=Responder.policy
    rows={}
    for mode in modes:
        if mode==5:Responder.policy=lambda a,z,h:route12.recover(a,z,h,Responder.original)
        elif mode:Responder.policy=lambda a,z,h:grit12.policy(a,z,h,Responder.original,mode)
        else:Responder.policy=Responder.original
        rows[mode]=run((11,m,name,n,seed))
    x=np.array([r['rows'][0]['orders']+r['rows'][1]['orders']for r in rows.values()])
    print(m,name,x.sum(1),flush=True)
    probe.actor=prior_actor
    return dict(idx=m,peer=name,modes=modes,seed=seed,n=n,orders=x.tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',nargs='+',type=int,default=[4,1,6])
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,3])
    p.add_argument('--names',nargs='+',default=['fixed','adjusted','broad'])
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--seed',type=int,default=8699243)
    c=p.parse_args()
    jobs=[(m,name,c.n,c.seed,c.modes)for m in c.maps for name in c.names]
    with ProcessPoolExecutor(4) as pool:result=list(pool.map(test,jobs))
    for m in c.maps:print(m,np.array([r['orders']for r in result if r['idx']==m]).sum((0,2)))
    save(D/f'{c.tag}.json',dict(config=vars(c),results=result))



