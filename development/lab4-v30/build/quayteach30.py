"""Collect action trajectories on disjoint wall kitchens, every peer on both sides of the partition."""
from bench30 import *
CACHE=HOME/'teaching'/'quay'
def compute():
    from supply29 import Cases,terrain
    from world29 import signature
    from realcross30 import partners
    from oartrain30 import locate
    import islands30
    src=Cases(argparse.Namespace(seed=985349))
    pool={**src.ids,**{r['m']:islands30.peers(r['m']) for r in islands30.rows('train',[3])}}
    forbidden=set()
    for f in (R27/'logs').glob('*-locked.json'):
        for h in read(f)['maps']:
            if 'grid'in h:forbidden.add(signature(h['grid']))
    for row in read(BUILD/'layouts.json'):
        if row['split']!='train':forbidden.add(signature(terrain(row['m'])['grid']))
    for r in islands30.rows('check'):forbidden.add(signature(terrain(r['m'])['grid']))
    assets={}
    for m,f in pool.items():
        q=terrain(m)
        if signature(q['grid']) in forbidden:continue
        assert q['family']=='handoff'and m%5==3 and len(f)<=6
        assets[m]=q,list(f)
    for m in (2,8):
        names=partners(m);fs=[]
        for k,h in names:
            path=locate(m,k);assert sha(path)==h;fs.append(path)
        assets[m]=public()[m],fs
    return assets
def domain():
    manifest=read(HOME/'teaching'/'quaymaps.json')
    items={int(m):(v[0],[Path(p)for p in v[1]])for m,v in manifest.items()}
    return items
def plans(cfg):
    budget(cfg.guard)
    agent,digest,_=load_model('dory')
    items=domain()
    CACHE.mkdir(parents=True,exist_ok=True)
    start=time.time()
    print('charts',len(items),'public peers',{m:len(items[m][1])for m in (8,2)},flush=True)
    jobs=[]
    for m,(spec,paths)in items.items():
        for j,path in enumerate(paths):jobs.append((m,j,spec,path))
    print('parts',cfg.part,cfg.parts,len(jobs),flush=True)
    s.bench25.public=lambda:{m:spec}
    s.bench25.file=lambda *unused:path
    for i,(m,j,spec,path)in enumerate(jobs):
        if i%cfg.parts!=cfg.part:continue
        f=CACHE/f'{m}_{j}.npz';desc=f.with_suffix('.json')
        b=read(desc)if desc.exists()else None
        if b:
            assert b['hash']==sha(f)and b['peer']==sha(path)and b['teacher']==digest
            continue
        budget(cfg.reserve);n=16 if m<10 else cfg.n;name=f'train{j}'
        seed=cfg.seed+1924543*m+27183*j
        output,hist=s.bench25.run_one(agent,s.bench25.Local,m,name,n,seed,True)
        assert np.array_equal(hist[:,:,:,10].sum(2),output['orders'])
        np.savez_compressed(f,tr=hist)
        save(desc,dict(hash=sha(f),m=m,id=j,map=spec['map_hash'],peer=sha(path),teacher=digest,summary=output,code=sha(Path(__file__)),steps=2*n*400))
        agent.sessions=[]
        if i//cfg.parts%7==0:
            gc.collect();print(i,m,j,round(float(np.mean(output['orders'])),3),round(time.time()-start,2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('part',type=int);ap.add_argument('parts',type=int)
    for k,d in dict(seed=5108191,n=8,guard=3180,reserve=2010).items():ap.add_argument('--'+k,type=int,default=d)
    plans(ap.parse_args())

