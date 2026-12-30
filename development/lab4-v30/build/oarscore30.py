"""Evaluate identical observation prefixes on development episodes only.
The C++ screening step ignores other, e.g. deadline overrides. Confirm improvements via Python.
"""
from oartrain30 import *
from peers28 import file
ROOT=HOME/'studies'/'lookout'
def dataset(m,pools):
    traces=[];draws=[];idx=[];tags=[];paths=[];scores=[];names=[];source={}
    for st in pools:
        root=HOME/'studies'/st/'islet'
        for f in sorted(root.glob(f'{m}-*.npz')):
            row=read(f.with_suffix('.json'));g=row['group'];name=row['name']
            if g in ('rule','bc')or name.startswith(('live64','live65','live66','live67','live70')):continue
            path=file(m,name)
            assert sha(path)==row['cfg']['peer']
            source[f.name]=sha(f)
            with np.load(f)as d:arr=d['tr']
            for i,v in enumerate(arr):
                for j,x in enumerate(v):
                    assert x[:,10].sum()==row['orders'][i][j]
                    mode=31 if m==9 else 17
                    at=np.nonzero((x[:,19]==mode)&(x[:,18]==0))[0]
                    first=int(at[0])if len(at)else 400
                    if first>=400:continue
                    idx.append([i,len(names),first])
                    draws.append(np.random.default_rng(row['seeds'][j]+2-i).random(400))
                    traces.append(x);tags.append((st if st!='chalk'else g))
                    scores.append(row['orders'][i][j])
            paths.append(path);names.append(name)
    assert len(set(names))==len(names)
    cfg=np.array(idx,'i2')
    dll=c.CDLL(str(P/('oarroom30.dll'if m==9 else 'oarhall30.dll')))
    for fn,args,ret in [('prepare24',[tr.I,tr.I,tr.I,tr.U,tr.U,tr.I],tr.I),('setup25',[],None),('bank24',[tr.I,tr.U],None),
                ('replay29',[tr.I]+[tr.U]*6+[tr.I],tr.I)]:
        entry=getattr(dll,fn);entry.argtypes=args;entry.restype=ret
    def select(m,key):
        return locate(m,key[1:]) if key.startswith('_')else paths[names.index(key)]
    tr.file=select
    tr.setup(dll,m,names+['_'+key for key in proxies(m)]);install(dll,m)
    return dll,cfg,np.array(draws,'f'),np.array(traces,'i2'),np.array(scores,'i'),np.array(tags),np.take(names,cfg[:,1]),source
def screen(args):
    budget(3210);m=args.m
    dll,cfg,u,x,base,g,names,source=dataset(m,args.st)
    dest=ROOT/('_'.join(args.st));dest.mkdir(exist_ok=True,parents=True)
    labels=['ppo','mid','stove','rust','cold','pg']
    print('m',m,{str(k):int((g==k).sum())for k in np.unique(g)},flush=True)
    for tag in args.actors:
        folder=HOME/'nets'/tag
        row=read(folder/'current.json')
        assert row['config']['m']==m
        for tick,key in row['checkpoints'].items():
            if args.ticks and int(tick)not in args.ticks:continue
            path=folder/('net'+tick+'.npz')
            assert sha(path)==key
            param=tr.joined(get_net(path,m))
            for start in args.start:
                for shake in args.shake or [int(m!=7)]:
                    dst=dest/f'{m}_{tag}_{tick}_{start}_{shake}.npz'
                    if dst.exists():
                        with np.load(dst)as z:
                            assert str(z['sha'])==key and np.array_equal(names,z['names'])
                            results=z['res']
                    else:
                        budget(2690);results=np.zeros((len(u),6),'i2');meta=cfg.copy()
                        if start:meta[:,2]=np.maximum(meta[:,2],start)
                        status=dll.replay29(len(u),meta.ctypes.data,u.ctypes.data,x.ctypes.data,param.ctypes.data,results.ctypes.data,None,shake)
                        assert 0<=status<60,(status,results[:,2].sum())
                        np.savez_compressed(dst,res=results,sha=key,base=base,grp=g,names=names,meta=meta,source=json.dumps(source))
                    d=results[:,0]-base
                    print(tag,tick,start,shake,'total',int(d.sum()),'zero',int((results[:,0]==0).sum()-(base==0).sum()),*(str(q)+'%+d'%d[g==q].sum() for q in labels if (g==q).sum()),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('m',type=int);a.add_argument('actors',nargs='+')
    a.add_argument('--start',type=int,nargs='+',default=[0]);a.add_argument('--shake',type=int,nargs='+')
    a.add_argument('--ticks',type=int,nargs='+');a.add_argument('--st',nargs='+',default=['chalk','stove','rust'])
    screen(a.parse_args())

