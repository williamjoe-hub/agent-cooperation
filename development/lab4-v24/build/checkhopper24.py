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
        @lru_cache(4)
        def loadbook(tag,m):
            g=6
            g={'weir':7,'trace':7,'fiber':8,'fibre':1}.get(tag,6)
            if tag=='fibre':tag='fiber'
            p=D/'react'/f'{tag}_{m}_{g}.bin'
            a=np.fromfile(p,'u8,u4,u4')
            assert sha(p)==read(p.with_suffix('.json'))['sha']
            return {6:(np.ascontiguousarray(a['f0']),a['f1'].astype('u1'),read(p.with_suffix('.json')).get('coding',6))}
        orig=sp.act
        def override(e,obs,old,m):
            if group.startswith('hop'):
                import hopper24
                return hopper24.play(e,obs,lambda ag,x:orig(ag,x,old,m),int(group[3:]))
            if group.startswith('dynamic'):
                import bridgepg24 as bp
                def reroute(ag,x):return orig(ag,x,old,m)
                return bp.apply(e,obs,reroute,m,int(group[7:]))
            if group==c.ref or group in ('original','real'):
                u=orig(e,obs,old,m)
                s=e.sense24;r=e.thopper24;w=e.record24
                if not hasattr(e,'log24'):e.log24=[]
                if r.t%16==0:
                    e.log24.append((r.t,w.last,w.since,w.fed,w.held,w.sold,w.frozen,w.static,list(w.stat.features()),list(getattr(r,'skill',[0.]*6)),list(getattr(r,'dist',[0.]*5)),list(s.prob),list(s.loss),r.win))
                return u
            elif group.startswith('bundle'):
                import larder24
                return larder24.play(e,obs,lambda x,y:orig(x,y,old,m),int(group[-1]))
            else:
                if not hasattr(e,'record24'):e.record24=sp.Record()
                w=e.record24
                w.observe(e,m)
                s=e.sense24;r=e.thopper24
                if not hasattr(e,'parking24'):e.parking24=SimpleNamespace()
                if group.startswith('free') and m==0:
                    u=esc.select(e,e.parking24,int(group[-1]))
                    if u is not None:
                        e.hits24=getattr(e,'hits24',0)+1
                        return u
                    # Use the true episode record exactly once.
                    prior=w.observe;w.observe=lambda e,m:None
                    u=orig(e,obs,old,m)
                    w.observe=prior
                    return u
                if e.active or r.t<2:return old(e,obs)
                if group.startswith(('weir','fiber','trace','laced')):
                    tag=group.split('+')[0]
                    if tag=='fiber':tag='fibre' if name=='delivery' else 'fiber'
                    if tag=='laced':tag='fibre' if s.lp[1]>max(s.lp[0],s.lp[2])+.5 else 'fiber'
                    if '+' in group and (r.t<12 or min(s.loss)>.11*r.t):return old(e,obs)
                    books=loadbook(tag,m)
                    u=de.decision(e,s.previous,6,books,obs['remaining'])
                    if u is not None:
                        e.hits24=getattr(e,'hits24',0)+1
                        return de.commit(e,u)
                    return old(e,obs)
                if r.t<14:return old(e,obs)
                tag=group.split('+')[0]
                if m==0 and '+' in group:
                    u=esc.select(e,e.parking24,int(group[-1]))
                    if u is not None:return u
                books=loadbook(tag,m)
                if any(h==9 for _,h in s.previous[5]) and de.decision(e,s.previous,6,books,obs['remaining']) is None:
                    u=tray24.choose(e,obs)
                    if u is not None:return u
                e.hits24=getattr(e,'hits24',0)+1
                return pi.react(e,obs,old,books,6,m)
            return orig(e,obs,old,m)
        sp.act=override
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
            batch=c.n
            ref=D/'pressure'/'base'/f'{m}_{name}.json'
            if not data and ref.exists():data=read(ref)
            seed=data.get('seed',c.seed)
            modes=['base']if c.ref=='base' else c.modes
            for group in modes:
                if group=='base'and data:continue
                assert group=='base' or data,(m,name)
                path=D/'pressure'/group/f'{m}_{name}.json'
                if path.exists()and not c.force:continue
                scores=[];counts=[];samples=[];start=time.perf_counter();max_time=0
                for i in range(2):
                    seeds=[seed+10739*l+767*m for l in range(batch)]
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
    run(p.parse_args())

