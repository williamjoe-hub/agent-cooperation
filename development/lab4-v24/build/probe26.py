"""Cross-check targeted rollouts using the exact same starts on every branch."""
from lab24 import *
from types import SimpleNamespace
import argparse
def run(c):
    src=R/'base' if c.ref=='base'else R/'candidates'/c.ref/'src'
    sys.path.insert(0,str(src))
    from submission import Agent
    from dynamics import initial,encode,decode,step
    from core import kitchen
    from scratchbench24 import Actor
    from collections import Counter
    stamp=freeze(src)
    if c.ref!='base':
        import specialist24 as sp,unblock24 as un,exit24 as esc
        import pilot24 as pi,tray24,decide24 as de
        from functools import lru_cache
        @lru_cache(1)
        def loadbook(tag,m):
            g=6
            g=7 if tag=='trace' else 8 if tag.startswith('stock') else 6
            p=D/'react'/f'{tag}_{m}_{g}.bin'
            a=np.fromfile(p,'u8,u4,u4')
            assert sha(p)==read(p.with_suffix('.json'))['sha']
            return {6:(np.ascontiguousarray(a['f0']),a['f1'].astype('u1'),read(p.with_suffix('.json')).get('coding',6))}
        import public26,guide24
        record=sp.Record.observe
        def memo(w,e,m):
            if w.old is e.sense24.previous:return
            return record(w,e,m)
        sp.Record.observe=memo
        sg=sp.act;gg=guide24.act
        def action(e,obs,old,m,*extra):
            parent=gg if extra else sg
            def prior():return parent(e,obs,old,m,*extra)
            if m not in (1,4,6,7):return prior()
            return public26.invoke(e,obs,m,prior,D/'nets'/c.net,int(group.split('-')[-1]))
        sp.act=guide24.act=action
    from frontier24 import guard
    guard(1730)
    a=Agent(src)
    for m in c.maps:
        spec=public()[m];k=kitchen(initial(spec,1))
        names=c.partners or ['pg24_1','pg24_2','pg24_11','pg24_12','pg24_13']+table(m)['pg']
        for name in names:
            guard(955)
            file=next((f for f in [D/'records'/l/f'{m}_{name}.json' for l in ('outside','base')] if f.is_file()),None)
            data=read(file) if file else {}
            israw=name.startswith(('scratch','wide','supply','serve'))
            if israw:data=read(D/'scratchtest/base'/f'{m}_{name}.json')
            batch=c.n
            ref=D/'pressure'/'base'/f'{m}_{name}.json'
            if not data and ref.exists():data=read(ref)
            batch=len(data['orders'][0]);seed=data.get('seed',c.seed)
            modes=['base']if c.ref=='base' else c.modes
            for group in modes:
                if group=='base'and data:continue
                assert group=='base' or data,(m,name)
                path=D/'pressure'/group/f'{m}_{name}.json'
                if path.exists()and not c.force:continue
                scores=[];counts=[];samples=[];start=time.perf_counter();max_time=0
                for i in range(2):
                    seeds=[seed+10739*l+767*m for l in range(batch)]
                    if israw:seeds=[seed+7919*l+791*m for l in range(batch)]
                    o=[initial(spec,s)for s in seeds]
                    for v in o[1::2]:v['players'].reverse()
                    a.reset([s+i+1 for s in seeds],i)
                    b=(lambda:Actor(m,name,[s+2-i for s in seeds],i^1))() if israw else opponent(name,m,[s+2-i for s in seeds],i^1)
                    z=[encode(k,v)for v in o];sold=[0]*batch
                    for t in range(400):
                        u=time.perf_counter()
                        aa=a.act_batch(o)
                        max_time=max(max_time,time.perf_counter()-u)
                        vv=b.act_batch(o)
                        for l,(p,d)in enumerate(zip(aa,vv)):
                            y,r=step(k,z[l],*((d,p)if i else(p,d)))
                            z[l]=y;sold[l]+=r;o[l]=decode(k,y,t+1)
                    samples.append([getattr(h,'log24',[]) for h in a.sessions])
                    scores.append(sold);counts.append([getattr(h,'hits24',0)for h in a.sessions])
                seconds=time.perf_counter()-start
                b=np.array(scores)
                source=np.array(data['orders'])[:,:batch] if data else b
                assert b.shape==source.shape
                save(path,dict(name=name,m=m,ref=source.tolist(),orders=scores,mode=group,parent=stamp,seed=seed,n=batch,hits=counts,wall=seconds,peak=max_time,samples=samples))
                print(group,m,name,int(source.sum()),int(b.sum()),'delta',int(b.sum()-source.sum()),'empty',int((source==0).sum()),int((b==0).sum()),'hits',int(np.sum(counts)),'wall',round(seconds,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ref');p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--partners',nargs='+');p.add_argument('--modes',nargs='+',default=['plot0'])
    p.add_argument('--seed',type=int,default=12855022);p.add_argument('--n',type=int,default=8)
    p.add_argument('--force',action='store_true')
    p.add_argument('--net',default='study2.npz')
    run(p.parse_args())

