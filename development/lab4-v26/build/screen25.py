"""Symmetric checkpoint screening against a development population. No final test partners."""
from drive25 import *
def decks(m,group):
    forms=[]
    for g in group.split('/'):
        if g.startswith('v'):
            v,steps=g[1:].split(':')
            l,r=v.split('-')
            forms.extend(f'live{x}-{h}'for x in range(int(l),int(r)+1)for h in steps.split(','))
        elif g=='pg':forms.extend(f'pg24_{x}'for x in range(11,23))
        elif g.startswith('raw,'):forms.extend(g[4:].split(','))
        else:forms.extend(names(m,g))
    return list(dict.fromkeys(n for n in forms if file(m,n).exists()))
def run(m,group,net,skip,per,low,high,seed,guardm):
    guard(guardm)
    root=ACT/net
    cfg=read(root/'current.json')['config']
    method=cfg['method']
    assert m==cfg['m']
    dll=lib(method)
    actors=decks(m,group)
    pos=setup(dll,m,actors)
    nx,ny,nz,na=cfg['shape']
    rows=40
    flux=np.empty((rows*400,nx),'f');hints=np.empty((rows*400,na),'f')
    rolls=np.empty((rows*400,16),'f');counts=np.empty(rows,'i')
    g=np.random.default_rng(seed)
    ids=np.repeat(np.arange(len(actors),dtype='i'),per)
    ss=np.stack([g.integers(0,len(pos),size=per)for _ in actors]).flatten()
    starts=pos[ss].copy()
    for b,v in enumerate(starts):
        if (v[b%2]//4%len(public()[m]['grid'][0])<len(public()[m]['grid'][0])//2)!=(b%4<2):v[:]=v[::-1].copy()
    temps=g.uniform(low,high,size=len(ids)).astype('f')
    out=D/'screens'/f'{net}_{seed}.json'
    model=(lambda p:int(p.stem[3:]))
    weights=sorted(root.glob('net*.npz'),key=model)
    weights=[v for i,v in enumerate(weights)if i%skip==0 or i==len(weights)-1]
    data=dict(actors=actors,net=net,per=per,group=group,temp=[low,high],seed=seed,skip=skip,rows=[])
    for path in weights:
        if available()<guardm-1250:guard(guardm-700)
        p=joined(np.load(path)[key]for key in 'AaBbCc')
        stats=[]
        start=time.perf_counter()
        for b in range(0,len(ids),rows):
            take=min(len(ids)-b,rows)
            z=dll.roll25(seed+b*61,take,1,*(v.ctypes.data for v in (starts[b:],ids[b:],temps[b:],p,flux,hints,rolls,counts)))
            assert 0<z<=take*400 and counts[:take].sum()==z
            first=np.cumsum(counts[:take])-counts[:take]
            u=np.add.reduceat(rolls[:z,5:],first)
            stats.extend((u[:,3]+u[:,7]).astype(int).tolist())
        state=dict(epoch=model(path),score=stats,sha=sha(path))
        data['rows'].append(state)
        save(out,data)
        s=np.asarray(stats).reshape(-1,per//4,2,2).mean((1,3))
        print(net,model(path),len(stats),round(np.mean(s),3),*np.round(s.mean(0),3),'zero',stats.count(0),'time',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('group');p.add_argument('agents',nargs='+')
    for k,d in dict(skip=2,per=20,low=.85,high=1.16,seed=284317,guard=2950).items():p.add_argument('--'+k,type=type(d),default=d)
    a=p.parse_args()
    for agent in a.agents:run(a.m,a.group,agent,a.skip,a.per,a.low,a.high,a.seed,a.guard)
