from lab25 import *
s=(D/'drive25.py').read_text(encoding='utf-8-sig')
a=s.index('def names(');b=s.index('def randomnet(')
s=s[:a]+'''import coastmates25 as water
from relaymates import terrain
def chart(j,steps=(0,32,64)):
    m=water.make(j);spec=terrain(m);o=initial(spec,17);k=kitchen(o)
    grid=np.ascontiguousarray(np.array(o['objects'],'i').ravel())
    pos=[]
    for r in range(48):
        z=encode(k,initial(spec,75431+47*r));pos.append(z[:2]if r%2==0 else z[1::-1])
    paths=[water.file(j,n)for n in steps]
    pool={str(j)+'_'+f.name:sha(f) for f in paths}
    params=joined(pad(f,len(grid))for f in paths)
    return pool,(k.w,grid,params,len(paths),np.array(pos,'i'))
def activate(dll,kit):
    w,grid,params,n,pos=kit
    assert dll.prepare24(1,w,len(grid),grid.ctypes.data,None,0)==2
    dll.setup25()
    dll.bank24(n,params.ctypes.data)
    return pos
''' + s[b:]
a=s.index('    roster=');b=s.index('    nx,ny',a)
s=s[:a]+'''    assert cfg.m<=24 and cfg.group=='water' and cfg.method=='coast25'
    pool={};decks={};N=3
    for j in water.RANGES['train'][:cfg.m]:
        meta,decks[j]=chart(j)
        pool.update(meta)
    cycle=np.random.default_rng(135313+cfg.seed)
    sequence=np.concatenate([cycle.permutation(cfg.m)for _ in range(1+cfg.steps//cfg.m)])
''' + s[b:]
s=s.replace("D/'drive25.py'","D/'coachcoast25.py',D/'coastmates25.py'").replace('        init=starts[','        j=int(sequence[epoch])if not mode else (epoch//cfg.save)%cfg.m\n        starts=activate(dll,decks[j])\n        init=starts[')
s=s.replace('row=dict(epoch=epoch,count=used','row=dict(epoch=epoch,board=j,count=used')
s=s.replace('default=[160,80,48,7]','default=[304,80,48,12]')
(D/'coachcoast25.py').write_text(s,encoding='utf8')
print(sha(D/'coachcoast25.py'))
