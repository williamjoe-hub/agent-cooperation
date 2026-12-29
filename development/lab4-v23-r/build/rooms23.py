"""Stratified replication on new kitchens from completely different map seeds."""
from lab23 import *
import argparse
def one(job):
    data,who,seed,n,tag=job
    folder=R/tag
    sys.path.insert(0,str(folder))
    from core import kitchen
    from dynamics import initial,encode,step,decode
    from submission import Agent
    assert Path(sys.modules['submission'].__file__).resolve().parent==folder
    a=Agent(folder)
    k=kitchen(initial(data,0))
    rows=[]
    for role in (0,1):
        seeds=[seed+i*1921 for i in range(n)]
        a.reset([s+role+1 for s in seeds],role)
        b=peer(who)
        b.reset([s+2-role for s in seeds],1-role)
        obs=[initial(data,s)for s in seeds]
        for x in obs[1::2]:x['players'].reverse()
        z=[encode(k,o) for o in obs]
        orders=[0]*n
        for t in range(400):
            u=a.act_batch(obs)
            v=b.act_batch(obs)
            if role:u,v=v,u
            for j,s0 in enumerate(z):
                z[j],inc=step(k,s0,u[j],v[j])
                orders[j]+=inc
                obs[j]=decode(k,z[j],t+1)
        rows.append(orders)
    print(tag,data['id'],who,sum(map(sum,rows)),flush=True)
    return dict(map=data['id'],family=data['family'],peer=who,seed=seed,counts=rows)
def run(tag):
    data=[generate(family,seed) for seed in range(7491452,7491468)for family in ("multiroom",)]
    peers=['indigo','pine','sous','scout','lagoon','quartz','oak','drift','peach','lime','steel']
    assert len(set(tuple(m['grid']) for m in data))==len(data)
    jobs=[(m,peers[idx%len(peers)],1583713+idx*41,6,tag)for idx,m in enumerate(data)]
    signature=freeze(R/tag)
    with ProcessPoolExecutor(4)as pool:rows=list(pool.map(one,jobs))
    assert signature==freeze(R/tag)
    save(R/'logs'/('rooms-'+tag+'.json'),dict(archive=signature,script=sha(Path(__file__)),maps=data,rows=rows))
def score():
    a,b=[read(R/'logs'/('rooms-'+tag+'.json'))for tag in ('base','src')]
    assert a['maps']==b['maps']and a['script']==b['script']==sha(Path(__file__))
    assert a['archive']==freeze(R/'base')and b['archive']==freeze(R/'src')
    for x,y in zip(a['rows'],b['rows']):
        assert all(x[c]==y[c]for c in ('map','peer','seed','family'))
    by={}
    for f in ['all',"multiroom"]:
        stack=np.array([[r['counts'] for r in h['rows'] if f=='all'or r['family']==f]for h in (a,b)])
        delta=stack[1]-stack[0]
        by[f]=dict(n=int(delta.size),orders=stack.sum((1,2,3)).tolist(),mean=float(delta.mean()),
                   gain=int(delta.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),zeros=(stack==0).sum((1,2,3)).tolist())
    print(by)
    save(R/'logs/rooms.json',by)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag in ('base','src'):run(tag)
        if tag in ('src','stats'):score()

