"""Reassess frozen differences under shared starts and shared policy initializations."""
from b26 import *
from blindplan26 import HOLD,HOLD_N
from paired26 import cluster,school
def run(out):
    guard(4200)
    folder=W/out
    tags=read(folder/'freeze.json')
    d=read(folder/'validation.json')
    assert tags['tag']==d['tag'] and set(HOLD)=={u['name']for u in d['details']}
    actors={u['name']:u for u in d['details']}
    assert len(set(tuple(row['seeds'])for row in actors.values()))==1
    changes={}
    for n in HOLD:
        u=actors[n]
        b=np.asarray(u['old']);y=np.asarray(u['new']);assert b.shape==y.shape==(2,HOLD_N)
        changes[n]=y-b
    # Warm starts and their late versions are always drawn in the same bootstrap cluster.
    def group(n):
        label=school(n)
        return 'joint+warm' if label in ['warm-start','joint'] else label
    kinds=('joint+warm','other-ppo','imitation','rule')
    clusters={kind:sorted({cluster(n)for n in HOLD if group(n)==kind})for kind in kinds}
    block={kind:np.stack([np.stack([changes[n].mean(0)for n in HOLD if cluster(n)==c]) for c in values]) for kind,values in clusters.items()}
    rng=np.random.default_rng(1102082026)
    K=20000
    indices=rng.integers(0,HOLD_N,(K,HOLD_N))
    def mean_trial(kind):
        x=block[kind].mean(1)
        if kind=='rule':x=np.broadcast_to(x.mean(0),(K,HOLD_N))
        else:x=x[rng.integers(len(x),size=(K,len(x)))].mean(1)
        return np.take_along_axis(x,indices,axis=1).mean(1)
    draws={k:mean_trial(k) for k in kinds}
    num={k:len(block[k])*block[k].shape[1]for k in kinds}
    assert sum(num.values())==len(HOLD)
    def combo(keys):return sum(draws[k]*num[k]for k in keys)/sum(num[k]for k in keys)
    draws['all']=combo(kinds)
    draws['learners']=combo(kinds[:-1])
    def stats(x):return dict(low=round(float(np.quantile(x,.025)),4),median=round(float(np.median(x)),4),high=round(float(np.quantile(x,.975)),4))
    ci={k:stats(x)for k,x in draws.items()}
    byactor={n:round(float(x.mean()),4) for n,x in changes.items()}
    bulk=np.stack(list(changes.values()))
    leave_one_out=[]
    for kind,cs in clusters.items():
        for c in cs:leave_one_out.append(float(np.mean([v for n,v in changes.items() if cluster(n)!=c])))
    info=dict(description='20,000 bootstrap samples. Paired roles, shared randomized starting columns, resampled trained partner identities within each family, same identity for warm and late snapshots. Public rule set held fixed. No inference on official partner mix.',
              clusters=clusters,episodes=int(bulk.size),actor_delta=byactor,
              positive_actors=int(sum(v>0 for v in byactor.values())),negative_actors=int(sum(v<0 for v in byactor.values())),
              leave_one_cluster_out=[round(min(leave_one_out),5),round(max(leave_one_out),5)],
              estimate=round(float(bulk.mean()),5),ci95=ci)
    save(folder/'validation_uncertainty.json',info)
    print(info)
if __name__=='__main__':run(sys.argv[1])
