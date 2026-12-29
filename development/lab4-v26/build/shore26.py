"""Shared geometries, options and local teammate pool for generalization."""
from landmates26 import *
import coach26 as teacher
from class26 import SUB,location
from coach26 import ACT,lib,pad,I,U,c,joined,randomnet,forward,sqrt
def menu(j,split=0):
    if split==0:return [f'stu{(j+a)%6}-{(8,15,24)[(j+a)%3]}'for a in range(2)]
    return []
def sample(j):
    m=world(j)
    spec=terrain(m);obs=initial(spec,45);k=kitchen(obs);l=np.array(obs['objects']).size
    costs=np.full((4*l,l),99,'i');cmd=np.full_like(costs,4)
    for c0 in list(k.onions)+list(k.plates)+list(k.goals)+list(k.counters)+list(k.pots):
        for s,t in k.dist[c0].items():costs[s,c0]=t;cmd[s,c0]=k.first[c0][s]
    ids=np.concatenate([costs.ravel(),cmd.ravel(),[k.relay.get(c0,-1)for c0 in range(l)],[int(s in k.feed)for s in range(4*l)],[int(k.ring),int(bool(k.bridge))]]).astype('i')
    models=[];record={}
    for i,n in enumerate(menu(j)):
        path=location(m,n);record[str(path.relative_to(R))]=sha(path)
        with np.load(path,allow_pickle=False)as z:models.extend(z[k]for k in 'AaBbCc')
        models.append(np.array([(.063,.032,.017,.049,.021)[(i+j)%5]],'f'))
    w=joined(models)
    grid=np.ascontiguousarray(np.array(obs['objects'],'i').ravel())
    pos=[]
    for r in range(64):
        z=encode(k,initial(spec,15946204+j*10003+47*r));pos.append(z[:2]if r%2==0 else z[1::-1])
    paths=[path26(j,n)for n in (0,32,64,96)]
    record.update({str(f.relative_to(R)):sha(f) for f in paths})
    params=joined(pad(f,l)for f in paths)
    return record,(k.w,grid,params,len(paths),np.array(pos,'i'),w,ids,len(menu(j)))
def activate(dll,kit):
    w,grid,params,n,pos,bc,ids,k=kit
    assert dll.prepare24(1,w,len(grid),grid.ctypes.data,None,0)==2
    dll.setup25()
    dll.bank24(n,params.ctypes.data)
    dll.course26.argtypes=[I,U,U];dll.course26.restype=None
    dll.course26(k,bc.ctypes.data,ids.ctypes.data)
    return pos
def getdata(cfg):
    a={};sets={}
    assert 0<cfg.m<=64
    for t in range(cfg.m):
        j=t if cfg.group=='full' else [k for k in range(64)if world(k)%5 in {'aisle':(1,4,2),'tight':(2,4),'ring':(1,),'open':(0,)}[cfg.group]][t]
        ids,sets[t]=sample(j)
        a.update(ids)
    return a,sets

