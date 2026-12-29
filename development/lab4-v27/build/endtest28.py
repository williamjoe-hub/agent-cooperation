"""Counterfactual replay on held-back teammates with the base policy as a matched reference."""
from splice28 import *
from finish28 import library,ACTIVE
from collections import defaultdict
import ctypes as c
OUT28=ROOT/'replay'/'end28'
def work(m,st,a):
    guard(a.guard)
    orig=fork27.setup;old=fork27.lib
    def setup(dll,m,names):
        r=orig(dll,m,names)
        install(dll,m);return r
    fork27.setup=setup
    fork27.lib=lambda _:train27.lib(library(m))
    try:sim=fork27.Roller(m,name=st)
    finally:fork27.setup=orig;fork27.lib=old
    f=sim.dll.review28
    f.argtypes=[c.c_int]+[c.c_void_p]*6+[c.c_int,c.c_void_p,c.c_int,c.c_int]
    f.restype=c.c_int
    g=sim.group;n=len(g)
    log=openfile(m,st)
    gates=ticks(m,log,[PAIR[m]])[0,:n]
    times=np.array((*BREAKS,400),'i')[gates]
    who,at=ACTIVE[m];shake=int(SOURCES[m][0].split(':')[-1])
    with np.load(D27/'act'/who/f'net{at}.npz')as z:net=train27.joined(z[x]for x in 'AaBbCc')
    early=np.maximum(sim.early,times)
    ids=sim.ids.copy();ids[:,2]=early
    result=np.zeros((n,6),np.int16)
    common=[n,ids.ctypes.data,sim.uniforms.ctypes.data,sim.tr.ctypes.data,net.ctypes.data,result.ctypes.data,None,shake]
    assert f(*common,None,400,0)>=0
    before=result[:,0].copy()
    assert (sim.test(who,at,times,shake)[:,0]==before).all()
    src=D27/'act'/f'{a.name}{m}'
    report=read(src/'current.json')
    OUT28.mkdir(exist_ok=True)
    for t in a.snap:
        p=src/f'net{t}.npz'
        if not p.exists():continue
        assert sha(p)==report['checkpoints'][str(t)]
        with np.load(p)as z:q=train27.joined(z[x]for x in 'AaBbCc')
        for start in a.start:
            for cutoff in a.cut:
                dest=OUT28/f'{a.name}_{m}_{st}_{t}_{start}_{cutoff}.npz'
                if dest.exists():continue
                ret=f(*common,q.ctypes.data,start,cutoff)
                assert 0<=ret<22,(st,m,ret)
                d=result[:,0]-before
                np.savez_compressed(dest,before=before,d=d,g=g,names=np.take(sim.names,sim.ids[:,1]),roles=sim.ids[:,0],stats=result)
                print(st,m,t,start,cutoff,np.round(result[:,3].mean(),2),*(str(c)+('%+d'%int(d[g==c].sum()))for c in sim.spans),flush=True)
def rank(m,name='finale',n=4):
    d=defaultdict(dict)
    for p in OUT28.glob(f'{name}_{m}_*.npz'):
        _,_,st,tag=p.stem.split('_',3)
        with np.load(p)as z:
            g=z['g'];diff=z['d'];before=z['before'];q=d[tag]
            for key in set(g):q[key]=int(diff[g==key].sum())
            q['w']=q.get('w',0)+int(sum(diff>0))
            q['l']=q.get('l',0)+int(sum(diff<0))
            q['z']=q.get('z',0)+int(sum(before+diff==0)-sum(before==0))
    cols=('mid','ppo','pg','cold','fresh','freshmid','z')
    score=[(round(np.dot(vals,[1,.8,.6,.75,1.2,1.2,-3])),k,vals,v['w'],v['l'])for k,v in d.items()if all(c in v for c in cols)for vals in [[v[c]for c in cols]]]
    print(m,len(score),*sorted(score,reverse=True)[:n]);return score
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--name',default='finale')
    for n,d in dict(start=[315,355],cut=[4,10,17],snap=[160,320,400]).items():p.add_argument('--'+n,type=int,nargs='+',default=d)
    p.add_argument('--guard',default=3550,type=int)
    a=p.parse_args()
    for m in a.maps:
        for st in ('chalk','stove'):work(m,st,a)
        rank(m,a.name,3)
