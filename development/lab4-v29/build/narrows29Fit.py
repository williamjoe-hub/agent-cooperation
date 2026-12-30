"""Off-policy, paired branch tests of local feedback on m7. Exports no peer parameters."""
from common29 import *
from dawntrain29 import locate,pretrained,tr,install
import argparse,ctypes as c,collections
DB=BUILD/'narrows29';DB.mkdir(exist_ok=True)
m=7
def refs(*args):
    return [x.ctypes.data if isinstance(x,np.ndarray) else x for x in args]
def get(dll,fn,args,val):
    f=getattr(dll,fn);f.argtypes=args;f.restype=val
def teacher():
    with np.load(pretrained(m),allow_pickle=False)as f:return tr.joined(f[z]for z in 'AaBbCc')
def load(names,paths):
    budget(3220)
    dll=c.CDLL(str(BUILD/'narrows29.dll'))
    I=c.c_int;U=c.c_void_p
    for fn,args,val in [
        ('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
        ('launchNarrows',[U,I,U,U],I),('changeNarrows',[I,U,U,I,I,I,I],None),
        ('sampleNarrows',[I,U,I,I],None),('runNarrows',[I,I]+[U]*6+[I],I),
        ('testNarrows',[I]*6+[U,U],I)]:get(dll,fn,args,val)
    tr.file=lambda m,name:paths[names.index(name)]
    tr.setup(dll,m,names)
    install(dll,m)
    dll.net=teacher()
    with np.load(BASE/'src/stochastic28_crest_7.npz',allow_pickle=False)as u:
        keys=u['keys'].astype('u8');actions=u['actions'].astype('u1')
    frame=dll.launchNarrows(*refs(dll.net,len(keys),keys,actions))
    print('actor bytes',frame,'peers',len(names),'free',available(),flush=True)
    return dll

def training(seed,split='mixed',each=16):
    folder=BUILD/'schoolstarts'
    source=read(folder/'m7.json');data=source['config']
    # Keep all peer families separate from validation, including earlier/later versions.
    names=[n for n in source['hashes']if n.startswith('mix')and int(n[3:].split('-')[0])in(118,119,120,121,131,132,133,134)]
    if split=='first':names=[n for n in names if int(n[3:].split('-')[0])<131]
    elif split=='second':names=[n for n in names if int(n[3:].split('-')[0])>=131]
    elif split!='mixed':raise ValueError(split)
    assert len(names)>0
    paths=[locate(m,name)for name in names]
    logs=[];info=[]
    for q,n in enumerate(names):
        path=folder/f'7-{n}.npz'
        assert sha(path)==source['hashes'][n]and sha(paths[q])==data['peers'][n]
        with np.load(path)as u:r=u['tr']
        for i,states in enumerate(r):
            a=states[:each,:,[i,i^1,2,3]]
            logs.extend(a);info.extend([[i,q,a.shape[1],1]]*len(a))
    logs=np.ascontiguousarray(logs,'i2')
    assert logs.shape==(len(names)*2*each,18,4),logs.shape
    uniforms=np.random.default_rng(seed).random((len(logs),400),dtype='f')
    groups=np.repeat(names,each*2)
    return names,paths,np.array(info,'i'),logs,uniforms,None,groups

def validation(st):
    from advance29 import data
    from signal26 import TICKS
    names,paths,meta,posterior,q,info,logs,u,base,g=data(7,st)
    i=np.arange(len(info));t=np.searchsorted(TICKS,info[:,2]).clip(0,len(TICKS)-1)
    late=posterior[i,t,2]>.4
    full=np.empty_like(logs)
    root=WORK/'studies'/st/'gale' if st!='stove' else R27/'studies'/st/'gale'
    for a,n in enumerate(names):
        file=root/f'7-{n}.npz'
        rec=read(file.with_suffix('.json'));mask=info[:,1]==a
        base[mask]=np.ravel(rec['orders'])
        if file.exists():full[mask]=np.load(file)['tr'].reshape(-1,400,24)
        else:full[mask]=logs[mask]
    return names,paths,np.ascontiguousarray(np.c_[info,late],'i'),np.ascontiguousarray(full[:,:,[0,1,6,7]],'i2'),u,base,g

def change(dll,settings,mapping=None):
    if mapping is None:keys=np.zeros(0,'u8');a=np.zeros(0,'u1')
    else:keys,a=mapping
    dll.changeNarrows(*refs(len(keys),keys,a,*settings))

def simulate(dll,data,watch=False,trace=False,sample=False):
    info,logs,u=data[2:5]
    budget(3220)
    n=len(info)
    keys=np.zeros((n,400),'u8') if watch else None
    result=np.zeros((n,6),'i2')
    episodes=np.zeros((n,400,12),'i2') if trace else None
    start=time.perf_counter()
    ret=dll.runNarrows(*refs(n,logs.shape[1],info,logs,u,result,keys,episodes,int(sample)))
    assert ret>=0,ret
    print('episodes',n,'steps',ret,'score',round(result[:,0].mean(),3),'changes',result[:,1].sum(),'secs',round(time.perf_counter()-start,2),flush=True)
    return result,keys,episodes

def fit(a):
    budget(3220);start=time.perf_counter()
    data=training(a.seed,a.split,a.each)
    names,paths,info,logs,u,base,groups=data
    dll=load(names,paths)
    f=DB/a.out
    assert not f.with_suffix('.json').exists()
    cfg=dict(parameters=vars(a),roster=names,peers=dict(zip(names,map(sha,paths))),inputs=memo([BUILD/'narrows29.cpp',BUILD/'narrows29.dll',BUILD/'narrows29Fit.py',BUILD/'schoolstarts/m7.json',pretrained(m),BASE/'src/stochastic28_crest_7.npz',OLDB/'act/forecast7.npz',OLDB/'act/orbit27.cpp',OLDB/'act/foresight27.h',D26/'coach/gym24.cpp']),phase='acquire')
    save(f.with_suffix('.json'),cfg)
    change(dll,(a.start,a.end,a.gap,a.mode))
    res,allkeys,_=simulate(dll,data,watch=True)
    k=allkeys[:,a.start:a.end]
    if a.minimum:k[res[:,0]<a.minimum]=0
    keys,count=np.unique(k[k>0],return_counts=True)
    rank=keys[np.argsort(-count,kind='stable')[:a.states]]
    print('unique',len(keys),'hits',int(count.sum()),'top',sorted(count,reverse=True)[:4],'cut',int(np.sort(count)[-len(rank)]),'mean by peer',[(n,round(float(np.mean(res[groups==n,0])),2))for n in names],flush=True)
    # Training snapshots retained only in this process.
    dll.sampleNarrows(*refs(len(rank),rank,a.reserve,a.seed+31))
    result,_,_=simulate(dll,data,sample=True)
    assert np.array_equal(result,res)
    trials=np.zeros((len(rank),a.probes,6,14),'f')
    sampled=np.zeros((len(rank),2),'i')
    total=0
    cfg.update(phase='playouts',episodes=len(groups),mean=float(res[:,0].mean()),count=len(rank))
    for s in range(0,len(rank),a.chunk):
        budget(3220)
        r=min(s+a.chunk,len(rank))
        tick=dll.testNarrows(*refs(s,r,a.probes,0,a.seed+678,a.horizon,trials[s:r],sampled[s:r]))
        assert tick>0;total+=tick
        if r==len(rank)or s%(a.chunk*5)==0:
            np.savez_compressed(f.with_suffix('.npz'),keys=rank[:r],stats=trials[:r],samples=sampled[:r],score=res)
            cfg.update(phase='done' if r==len(rank)else'playouts',through=r,elapsed=round(time.perf_counter()-start,2),simulated=total,archive=sha(f.with_suffix('.npz')))
            save(f.with_suffix('.json'),cfg)
            print(a.out,'complete',r,len(rank),'transitions',total,'secs',cfg['elapsed'],'free',available(),flush=True)
def sanity(st):
    data=validation(st)
    dll=load(*data[:2]);change(dll,(22,296,4,0))
    y,keys,ep=simulate(dll,data,watch=True,trace=True)
    _,_,info,logs,u,base,g=data
    d=y[:,0]-base
    diff=(ep[:,:,6]!=logs[:,:,2])
    first=np.where(diff.any(axis=1),diff.argmax(axis=1),400)
    print('reference check',int((d!=0).sum()),d.sum(),dict(collections.Counter(first).most_common(8)))
    for q in np.unique(g):
        ix=g==q
        print(q,'delta',int(d[ix].sum()),'games',int(ix.sum()),'same',round((first[ix]==400).mean(),3),'<290',int((first[ix]<290).sum()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('--sanity',action='store_true')
    for k,d in dict(seed=35752784,states=400,probes=24,reserve=42,horizon=112,start=30,end=296,gap=5,mode=0,minimum=8,chunk=12,split='mixed',each=16).items():p.add_argument('--'+k,type=type(d),default=d)
    a=p.parse_args()
    if a.sanity:sanity(a.out)
    else:fit(a)
