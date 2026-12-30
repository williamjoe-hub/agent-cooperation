"""Replay experimental branches to get exact cut-state descriptors and inspect divergence."""
from shoals30 import *
from shoalview30 import Record,aligned,geometry
def process(cfg,f):
    path=f.parent.parent/(cfg.set+'_vectors')/f.name
    path.parent.mkdir(parents=True,exist_ok=True)
    info=read(f.with_suffix('.json'))
    assert info['sha']==sha(f)
    trace=info['sha']
    m=info['m']
    code=memo([Path(__file__),P/'shoalview30.py'])
    if path.is_file():
        rec=read(path.with_suffix('.json'))
        assert rec['sha']==sha(path) and rec['trace']==trace and rec['code']==code
        return
    budget(cfg.guard)
    spec=atlas.nc.terrain(m)
    assert spec['map_hash']==info['recipe']['layout']
    k=atlas.nc.kitchen(atlas.nc.initial(spec,0))
    with np.load(f)as x:
        meta=x['meta'];pos=x['positions'];moves=x['actions'];result=x['orders']
    # Features use the public observation history up to but excluding the new action.
    data=[];earned=[]
    for j,((role,who,tick),pair) in enumerate(zip(meta,pos)):
        i=int(role);u,v=map(int,pair);z=aligned((u,v,1,1,(23,23),()),i)
        actor=Record(k,i);income=0
        for t in range(int(tick)):
            actor.note(aligned(z,i))
            a,b=map(int,moves[j,0,t])
            z,r=step(k,z,*((b,a)if i else(a,b)))
            income+=r
        actor.note(aligned(z,i));earned.append(income)
        data.append(actor.vector())
        if j<cfg.verify:
            for c in range(len(result[j])):
                state=z
                score=income
                for x,y in moves[j,c,int(tick):]:
                    a,b=int(x),int(y)
                    state,r=step(k,state,*((b,a)if i else(a,b)))
                    score+=r
                assert score==result[j,c],(m,j,c,score,result[j,c])
    np.savez_compressed(path,X=np.asarray(data,'f'),Y=result,meta=meta,earned=np.array(earned,'i2'))
    save(path.with_suffix('.json'),dict(sha=sha(path),trace=trace,code=code))
    print(m,len(data),len(data[0]),round(float(np.mean(earned)),3),flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('set')
    for key,d in dict(guard=2590,split=1,fold=0,verify=4).items():q.add_argument('--'+key,type=int,default=d)
    cfg=q.parse_args()
    for path in sorted((ROOT/cfg.set).glob('*.json'))[cfg.fold::cfg.split]:
        process(cfg,path.with_suffix('.npz'))

