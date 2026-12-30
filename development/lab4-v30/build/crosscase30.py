"""Evaluate interventions against real incumbent games. The paired control never runs through a substitute actor."""
from realcross30 import partners
from setup30 import *
from oartrain30 import tr,locate
from pierboard30 import layout
import transitscore30 as api
import transitmap30 as road
import mingle30 as mix
import argparse

def logs(root,m,collection):
    accepted=dict(collection)
    for path in sorted(root.glob('*.json')):
        desc=read(path);b=desc['basis'];key=b['name']
        assert b['m']==m and b['peer']==accepted[key] and b['group']==collection.index((key,b['peer']))
        assert sha(path.with_suffix('.npz'))==desc['hash']
        yield path,desc
def switches(h,which):
    shape=h.shape[:2];n=int(np.prod(shape))
    # All times depend only on sample index. The cost of a late course change is learned explicitly.
    cuts=np.array([18,30,47,71,104,162,229],np.int16)
    v=np.arange(n,dtype=np.int16)
    if which==0:return np.full(n,21,'i2')
    if which==1:return cuts[1+(v*5+2)%6]
    if which==2:return cuts[(v+1)%7]
    if which==3:return np.full(n,45,'i2')
    raise KeyError(which)
def setup(m,names):
    dll=api.host()
    k,board,geo=layout(public()[m]);geo=road.encode(k,mix.local(k,geo))
    fn=tr.file;tr.file=locate
    tr.setup(dll,m,names)
    tr.file=fn
    return dll,geo
def simulate(pack,info,group,w,engine,which):
    seed=info['summary']['seeds']
    clear=np.ascontiguousarray(pack.reshape(-1,400,24),'i2')
    rounds=clear.shape[0]
    raw=np.asarray([np.random.default_rng(s+2-i).random(400)for i in (0,1)for s in seed],'f')
    meta=np.column_stack((np.repeat(np.arange(2),len(seed)),np.full(rounds,group),switches(pack,which))).astype('i2')
    assert meta.flags.c_contiguous and len(meta)==rounds
    view=np.zeros((rounds,400,5),'i2')
    res=np.zeros((rounds,6),'i2')
    dll,g=engine
    rc=dll.replay30(g.ctypes.data,rounds,meta.ctypes.data,raw.ctypes.data,clear.ctypes.data,w.ctypes.data,res.ctypes.data,-1,1,view.ctypes.data)
    assert rc>=0 and np.array_equal(res[:,5].sum(),rc)
    assert (view[:,:,-1][:,1:]-view[:,:,-1][:,:-1]>=0).all()
    # Verify the prefix on every sample and never overwrite an episode still in self-play.
    ok=clear[np.arange(rounds),meta[:,2],18]==0
    for j,t in enumerate(meta[:,2]):
        assert np.array_equal(clear[j,:t,6:8],view[j,:t,:2])
        assert np.array_equal(clear[j,:t,10].cumsum(),view[j,1:t+1,4])
    return dict(meta=meta,res=res,ok=ok,pace=view[:,:,4].mean(1).astype('f'),
                head=view[np.arange(rounds),meta[:,2],0],raw=clear[:,:,10].sum(1).astype('i2'),rate=clear[:,:,10].cumsum(1).mean(1).astype('f'))
def run(cfg):
    budget(cfg.guard)
    folder=HOME/'nets'/cfg.tag
    wfile=folder/f'net{cfg.step}.npz'
    digest=sha(wfile)
    assert digest==read(folder/'current.json')['checkpoints'][str(cfg.step)]
    w=api.model_read(wfile)
    assert w.size>0
    m=cfg.m
    groups=partners(m)
    names=[name for name,h in groups]
    assert 0<len(names)<=128
    engine=setup(m,names)
    base=HOME/'supply'/cfg.base/f'room{m}'
    out=HOME/'supply'/'results'/f'{cfg.base}_{m}_{cfg.tag}{cfg.step}';out.mkdir(exist_ok=True,parents=True)
    scripts=memo([P/n for n in ('crosscase30.py','transit30.h','transithost30.dll','transitmap30.py')])
    seen=set(); t0=time.perf_counter();count=0;diff=0
    while True:
        queued=0
        for idx,name in enumerate(names):
            if idx%cfg.parts!=cfg.part:continue
            for wave in range(cfg.rounds):
                if (name,wave) in seen:continue
                f=base/f'{name}_r{wave}.json'
                if not f.is_file():continue
                budget(cfg.reserve)
                queued+=1
                desc=read(f);info=desc['basis']
                assert info['name']==name and info['m']==m and info['peer']==groups[idx][1]
                assert sha(f.with_suffix('.npz'))==desc['hash']
                with np.load(f.with_suffix('.npz')) as stream:pack=stream['tr']
                for which in cfg.draws:
                    where=out/f'{f.stem}_d{which}.npz'
                    proof=dict(model=digest,base=desc['hash'],actor=name,actors=idx,source=scripts,draw=which)
                    note=where.with_suffix('.json')
                    if note.exists():
                        rec=read(note);assert rec['proof']==proof and rec['sha']==sha(where)
                        continue
                    r=simulate(pack,desc,idx,w,engine,which)
                    np.savez_compressed(where,**r)
                    assert np.array_equal(r['raw'],np.ravel(desc['summary']['orders']))
                    d=r['res'][:,0]-r['raw']
                    count+=len(d);diff+=int(d.sum())
                    save(note,dict(proof=proof,sha=sha(where),delta=int(d.sum()),active=int(r['ok'].sum()),mismatch=int(r['res'][:,5].sum())))
                seen.add((name,wave))
                if len(seen)%8==1:print('cross',cfg.tag,cfg.part,len(seen),count,diff,'s',round(time.perf_counter()-t0,2),flush=True)
        need=cfg.rounds*len(range(cfg.part,len(names),cfg.parts))
        if len(seen)==need or not cfg.watch:break
        if not queued:
            assert time.perf_counter()-t0<7200,'source did not finish'
            time.sleep(8)
    print('saved',len(seen),need,count,diff,round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('m',type=int);arg.add_argument('tag');arg.add_argument('step',type=int);arg.add_argument('part',type=int);arg.add_argument('parts',type=int)
    arg.add_argument('--draws',nargs='+',type=int,default=[0,1])
    arg.add_argument('--watch',action='store_true')
    for k,v in dict(guard=3120,reserve=1760,base='dory',rounds=2).items():arg.add_argument('--'+k,type=type(v),default=v)
    run(arg.parse_args())
