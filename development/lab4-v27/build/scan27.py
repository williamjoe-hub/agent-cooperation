"""Measure direct and gated policy improvements under common primitive action tapes."""
from crossval27 import *
from predictor27 import install,width,model
def check(m,models,study,from_ep,to_ep,extra=False):
    original=fork27.setup
    def patch(dll,m,names):
        r=original(dll,m,names)
        install(dll,m);return r
    fork27.setup=patch
    fork27.lib=lambda _:train27.lib(model(m))
    try:a=fork27.Roller(m,name=study)
    finally:fork27.setup=original
    d=openfile(m,study)
    g=a.group;y=a.base;n=len(y)
    assert np.array_equal(d['g'][:n],g)
    avail=timed(m,d,vs=[1,4,2,5])
    times=[np.full(n,21,'i'),*avail[:,:n]]
    sections=3 if not extra else 5
    outdir=ROOT/'replay'/('fore'+study)
    outdir.mkdir(exist_ok=True,parents=True)
    for net in models:
        log=read(train27.ACT/net/'current.json')
        assert log['config']['m']==m
        for at in sorted(map(int,log['checkpoints'])):
            if at<from_ep or at>to_ep:continue
            for z in (0,1):
                out=outdir/f'{m}_{net}_{at}_{z}.npz'
                if out.exists():
                    with np.load(out)as v:
                        if len(v['scores'])>=sections:continue
                stage=[]
                for t in times[:sections]:
                    st=a.test(net,at,t,z)
                    assert st[:,2].sum()<15
                    stage.append(st[:,0])
                scores=np.array(stage)
                np.savez_compressed(out,scores=scores,y=y,g=g,roles=a.ids[:,0],names=np.take(a.names,a.ids[:,1]),sha=log['checkpoints'][str(at)])
                print(m,net,at,z,study,'gain',(scores-y).sum(1).tolist(),flush=True)
def score(m,idx=1,top=5):
    rec={}
    for study in ('chalk','stove'):
        outdir=ROOT/'replay'/('fore'+study)
        for out in outdir.glob(str(m)+'_*.npz'):
            with np.load(out)as v:
                if len(v['scores'])<=idx:continue
                d=v['scores'][idx]-v['y'];g=v['g'];key=out.stem.split('_',1)[1]
                row=rec.setdefault(key,{})
                for h in set(g):row[h]=int(d[g==h].sum())
    rank=[]
    cols=('mid','ppo','cold','pg','fresh','freshmid')
    for k,r in rec.items():
        if len(r)<6:continue
        vals=[r[a]for a in cols]
        u=vals[0]+1.3*vals[1]+.67*vals[2]+.65*vals[3]+sum(vals[-2:])
        rank.append((round(u),k,vals))
    print(m,idx,len(rank),*sorted(rank,reverse=True)[:top])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('nets',nargs='+')
    p.add_argument('--low',type=int,default=300)
    p.add_argument('--high',type=int,default=4200)
    p.add_argument('--guard',type=int,default=4290)
    p.add_argument('--extra',action='store_true')
    v=p.parse_args();guard(v.guard)
    for s in ('stove','chalk'):
        check(v.m,v.nets,s,v.low,v.high,v.extra)

