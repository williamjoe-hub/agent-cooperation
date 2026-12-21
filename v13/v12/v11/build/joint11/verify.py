from probe import *
from joint11 import Team,upgrade,options

def test(job):
    family,mapseed,env,n=job
    m=generate(family,mapseed)
    k,states,opt=start(m,n,env)
    result=joint(Team,k,states,opt)
    baseline=joint(Base,k,states,opt)
    assert all(x[:7]==y[:7]for x,y in zip(result['actions'],baseline['actions']))
    assert all(x>=y for x,y in zip(result['orders'],baseline['orders']))
    net=sum(result['orders'])-sum(baseline['orders'])
    ticks=[result['cost'][t] for t in (7,9,11)]
    print(family,mapseed,net,[round(t,3) for t in ticks],round(sum(result['cost']),2),flush=True)
    for x in (result,baseline):
        x['actions']=[hashlib.sha256(bytes(p)).hexdigest() for p in x['actions']]
        x['cost']={i:v for i,v in enumerate(x['cost']) if i in (0,1,3,5,7,9,11)}
    return dict(family=family,mapseed=mapseed,env=env,n=n,candidate=result,baseline=baseline,net=net)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--n',type=int,default=16);p.add_argument('--maps',type=int,default=4)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=9018441)
    p.add_argument('--env',type=int,default=9938471)
    c=p.parse_args()
    jobs=[(f,c.seed+i*5+j,c.env+i*1000+j*100,c.n)for i in range(c.maps)for j,f in enumerate(FAMILIES) if f not in ('handoff','open')]
    sig=sha(D/'joint11.py')
    with ProcessPoolExecutor(c.workers)as pool:rows=list(pool.map(test,jobs))
    assert sig==sha(D/'joint11.py')
    stats=dict(net=sum(r['net']for r in rows),pairs=sum(r['n']for r in rows),
               peak=max(r['candidate']['cost'][t]for r in rows for t in (7,9,11)))
    save(c.name+'.json',dict(config=vars(c),module=sig,base=sha(R/'base/oj.zip'),stats=stats,rows=rows))
    print(stats)
