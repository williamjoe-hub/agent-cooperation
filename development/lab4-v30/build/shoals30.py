"""Paired counterfactual expert trajectories on procedural training-only boards.
The routing network sees geometry and the public play prefix, not the partner name.
"""
from setup30 import *
import islands30 as extra,atlasmake30 as atlas
import pierscore30 as atlas_actor,helmscore30 as movement,junctionscore30 as junction
from dynamics import step
import argparse,collections
from functools import lru_cache
from pierboard30 import layout
from navcatalog30 import enable
atlas.traffic.AC=BUILD/'nets'
ROOT=HOME/'teaching/shoals'
CHOICE={
 4:('lighthouse1920:2','cliff1200:2','stream4200:1','arbor8400','marble10400'),
 2:('summitpass1200:1','lighthouse1920:2','stream4500:1','arbor7140','marble10400'),
 1:('shoal4800:1','meadow2000:1','buoy2700:1','arbor7140','marble9880'),
 0:('meadow2000:1','shoal4800:1','buoy4500:1','arbor7140','marble9880')}
def group(tag):
    if tag.startswith(('summitpass','stream','buoy')):return atlas.traffic
    if tag.startswith('arbor'):return atlas_actor
    if tag.startswith('marble'):return movement
    if tag.startswith('jasmine'):return junction
    return atlas.simple
@lru_cache(22)
def load(tag):
    engine=group(tag)
    if ':' not in tag:
        name=tag.rstrip('0123456789');step=tag[len(name):]
        file=HOME/'nets'/name/f'net{step}.npz'
        stamp=sha(file);assert stamp==read(file.parent/'current.json')['checkpoints'][step]
        return engine.model_read(file),stamp
    return engine.policy(tag.split(':')[0])
@lru_cache(6)
def library(engine):
    return engine.simulator() if engine in (atlas.simple,atlas.traffic)else engine.host()

def prefix(steps,k,ids,orig,actions,full=False):
    for row in range(len(ids)):
        role=int(ids[row,0]);u,v=map(int,orig[row]);z=(u,v,1,1,(23,23),())
        upto=400 if full else min(400,int(ids[row,2])+1)
        for t in range(upto):
            x,y=map(int,actions[row,t,:2])
            s,q,h,g,ts,items=z
            steps[row,t,:8]=s,q,h,g,*ts,x,y
            if role:
                (q,s,g,h,ts,items),r=step(k,(q,s,g,h,ts,items),y,x)
                z=s,q,h,g,ts,items
            else:z,r=step(k,z,x,y)
            steps[row,t,8:11]=z[2],z[3],r
    return steps
class Pool:
    def __init__(self,spec,peers):
        self.geo=None;self.spec=spec;self.k=atlas.nc.kitchen(atlas.nc.initial(spec,11))
        self.params=atlas.nc.config(spec,peers,0)
        self.registered=set()
    def play(self,tag,ids,u,hz):
        engine=group(tag)
        lib=library(engine);model,stamp=load(tag)
        k=self.k;n=len(ids)
        if engine not in self.registered:
            if engine in (atlas.simple,atlas.traffic):enable(lib,self.params)
            else:
                if self.geo is None:self.geo=layout(self.spec)[-1]
                board=self.params[1];assert lib.prepare24(1,k.w,len(board),board.ctypes.data,None,0)==2
                lib.setup25();lib.bank24(self.params[3],self.params[2].ctypes.data)
            self.registered.add(engine)
        end=np.empty((n,6),'i2')
        if ':' in tag:
            view=int(tag.split(':')[1])
            form=tuple(np.ascontiguousarray(x,'i')for x in engine.frames(k,view))
            ptr=lib.forms29(len(form[0]),*(x.ctypes.data for x in (*form,model)))
            actions=np.empty((n,400,4),'i2')
            rc=lib.resumeRef29(n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,ptr,end.ctypes.data,actions.ctypes.data,1)
            obs=actions[:,:,2]
        else:
            actions=np.empty((n,400,5),'i2')
            rc=lib.replay30(self.geo.ctypes.data,n,ids.ctypes.data,u.ctypes.data,hz.ctypes.data,model.ctypes.data,end.ctypes.data,-1,1,actions.ctypes.data)
            obs=actions[:,:,4]
        assert 0<=rc<=max(8,n//4),(tag,rc)
        assert np.all(actions[:,:,:2]>=0) and np.all(actions[:,:,:2]<6),(tag,actions[0,-1])
        return end[:,0].copy(),np.ascontiguousarray(actions[:,:,:2],'u1')
def produce(m,files,cfg,variants):
    f=ROOT/cfg.name/f'{m}.npz';board=atlas.nc.terrain(m)
    f.parent.mkdir(parents=True,exist_ok=True)
    recipe=dict(layout=board['map_hash'],experts={tag:load(tag)[1]for tag in variants},
        peers=memo(files),n=cfg.n,seed=cfg.seed,rounds=cfg.rounds)
    if f.exists():
        record=read(f.with_suffix('.json'))
        assert record['recipe']==recipe and record['sha']==sha(f)
        return
    budget(cfg.guard)
    begin=time.perf_counter();n=cfg.n
    rng=np.random.default_rng(cfg.seed+17391*m)
    pool=Pool(board,files)
    k=pool.k;free=np.array(sorted(k.floor))
    idx=np.argwhere(free[:,None]!=free[None,:])
    positions=4*free[idx[rng.integers(0,len(idx),n)]]+rng.integers(0,4,(n,2))
    ids=np.zeros((n,3),'i2');ids[:,0]=np.arange(n)%2;ids[:,1]=(np.arange(n)//2)%len(files)
    u=rng.random((n,400),dtype='f')
    hz=np.zeros((n,400,24),'i2');hz[:,0,:2]=positions;hz[:,0,2:4]=1;hz[:,0,4:6]=23
    base,acts=pool.play(variants[0],ids,u,hz)
    # The switch time is sampled without looking at the outcome.
    times=rng.choice(np.array(cfg.rounds),n)
    ids[:,2]=times
    prefix(hz,k,ids,positions,acts)
    outcomes=[base];traces=[acts]
    for tag in variants[1:]:
        score,x=pool.play(tag,ids,u,hz)
        assert np.array_equal(x[np.arange(400)[None,:]<times[:,None]],acts[np.arange(400)[None,:]<times[:,None]])
        outcomes.append(score);traces.append(x)
    scores=np.stack(outcomes,1)
    np.savez_compressed(f,orders=scores,meta=ids,positions=positions.astype('i2'),actions=np.stack(traces,1))
    record=dict(m=m,recipe=recipe,sha=sha(f),code=memo([Path(__file__),P/'atlasmake30.py',P/'piercomp30.dll',P/'helmhost30.dll',P/'nav30.dll',BUILD/'council29.dll']),
        orders=scores.mean(0).tolist(),simulated=len(variants)*n*400,secs=round(time.perf_counter()-begin,2))
    save(f.with_suffix('.json'),record)
    print('train',m,board['family'],np.round(scores.mean(0),2).tolist(),round(float(scores.max(1).mean()),2),record['secs'],flush=True)
def cases(cfg):
    initial=atlas.catalogue()
    extended=extra.rows('train',cfg.families)
    incoming={row['m']:None for row in extended}
    opts={}
    if cfg.source in ('all','first'):opts.update({k:v for k,v in initial.items()if k%5 in cfg.families})
    if cfg.source in ('all','next'):opts.update(incoming)
    start=time.perf_counter()
    for m in list(opts)[cfg.fold::cfg.split]:
        if opts[m] is None:
            if not (extra.target(m)/'done.json').exists():continue
            files=extra.peers(m)
        else:files=opts[m]
        produce(m,files,cfg,CHOICE[m%5])
    print('finished',round(time.perf_counter()-start,1))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    for name,v in dict(seed=231977,n=64,guard=2480,source='first',fold=0,split=1).items():a.add_argument('--'+name,type=type(v),default=v)
    a.add_argument('--families',nargs='+',type=int,default=[4,2])
    a.add_argument('--rounds',nargs='+',type=int,default=[25,44,65,96,128,164,211,255])
    cases(a.parse_args())
