"""Fork from gate-matched prefixes and compare learned, tabular and mixed continuations."""
from priority27 import *
from contextlib import contextmanager
PAIR={1:4,6:3,7:3,4:7,9:7}
def roller(m,st):
    orig=fork27.setup;prior=fork27.lib
    def setup(dll,m,names):
        r=orig(dll,m,names)
        install(dll,m);return r
    fork27.setup=setup
    fork27.lib=lambda _:train27.lib('aisle28' if m==9 else 'flight28')
    try:a=fork27.Roller(m,name=st)
    finally:fork27.setup=orig;fork27.lib=prior
    a.fn=a.dll.resume28
    a.fn.argtypes=[train27.I]+[train27.U]*6+[train27.I];a.fn.restype=train27.I
    f=a.dll.table28;f.argtypes=[train27.I]+[train27.U]*3;f.restype=train27.I
    return a
def inject(a,branch,m):
    if branch=='skip':
        a.dll.table28(0,None,None,None);return
    p=D27/'rail'/branch/f'm{m}.npz'
    with np.load(p)as f:
        data=[np.ascontiguousarray(f[k],t)for k,t in zip(('keys','actions','count'),('u8','i','i'))]
        n=len(data[0]);assert n==a.dll.table28(n,*(q.ctypes.data for q in data))
def run(m,groups,mods,modes,st,program=None):
    guard(3420)
    a=roller(m,st)
    d=openfile(m,st);g=a.group;y=a.base;n=len(y)
    assert np.array_equal(d['g'][:n],g)
    if not modes:modes=[PAIR[m]]
    times=np.array((*BREAKS,400),'i')[ticks(m,d,modes)[:,:n]]
    spec=program or SOURCES[m][0]
    name,at,z=spec.split(':')
    folder=ROOT/'replay'/'splice28';folder.mkdir(exist_ok=True)
    for branch in groups:
        inject(a,branch,m)
        for mode,t in zip(modes,times):
            for cfg in ([0]if branch=='skip'else mods):
                out=folder/f'{m}_{st}_{name}_{at}_{z}_{branch}_{mode}_{cfg}.npz'
                if out.exists():continue
                q=a.test(name,int(at),t,int(z)+2*cfg)
                assert q[:,2].sum()<25
                np.savez_compressed(out,y=y,stats=q,d=q[:,0]-y,g=g,t=t,names=np.take(a.names,a.ids[:,1]),roles=a.ids[:,0],sha=sha(D27/'act'/name/f'net{at}.npz'))
                print(m,st,branch,mode,cfg,np.round(q[:,3:5].mean(0),1),*(str(c)+('%+d'%int((q[:,0]-y)[g==c].sum()))for c in a.spans),flush=True)
def rank(m,limit=6):
    from collections import defaultdict
    folder=ROOT/'replay'/'splice28'
    data=defaultdict(dict)
    for k in folder.glob(f'{m}_*.npz'):
        _,study,stamp=k.stem.split('_',2)
        with np.load(k)as a:
            g=a['g'];d=a['d'];y=a['y'];rec=data[stamp]
            for c in set(g):rec[c]=int(d[g==c].sum())
            rec['z']=rec.get('z',0)+int(np.sum(y+d==0)-np.sum(y==0))
    cols=['mid','ppo','pg','cold','fresh','freshmid','z']
    vals=[(round(np.dot([1,.75,.65,.9,1.6,1.6,-4],a)),k,a)for k,r in data.items() if all(c in r for c in cols)for a in [[r[c]for c in cols]]]
    print(m,'of',len(vals),*[x for x in vals if 'skip'in x[1]and x[1].endswith(f'_{PAIR[m]}_0')][:1],*sorted([x for x in vals if 'skip'not in x[1]],reverse=True)[:limit])
    return vals
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('maps',nargs='+',type=int)
    p.add_argument('--groups',nargs='+',default=['skip','score'])
    p.add_argument('--mods',nargs='+',type=int,default=[0,1,2,16,64,512,4096])
    p.add_argument('--modes',nargs='+',type=int)
    p.add_argument('--st',nargs='+',default=['chalk','stove'])
    p.add_argument('--spec')
    a=p.parse_args()
    for m in a.maps:
        for st in a.st:run(m,a.groups,a.mods,a.modes,st,a.spec)
        rank(m,2)
