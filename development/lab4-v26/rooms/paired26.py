from b26 import *
import re
def school(peer):
    if peer in RULES:return 'rule'
    if peer.startswith(('bc_','meteor_')):return 'imitation'
    if peer.startswith(('mate','live')):return 'joint'if not peer.endswith('-0')else 'warm-start'
    if peer.startswith('pg'):return 'other-ppo'
    return 'raw'
def cluster(peer):
    if peer.startswith(('mate','live')):return peer.split('-')[0]
    return peer
def paired(root,tag,output=None):
    p=W/'studies'/root
    def series(f):
        doc=read(f)
        return np.array(doc['orders']),doc['seeds'],doc
    compare={}
    for f in sorted((p/tag).glob('9-*.json')):
        q,s,v=series(f);b,s0,u=series(p/'base'/f.name);assert s==s0 and q.shape==b.shape
        compare[v['name']]=(b,q,u,v)
    rng=np.random.default_rng(30201733)
    report={}
    assert len(compare)>0
    for section in sorted(set(map(school,compare)))+['joint+warm','all']:
        target={name:r for name,r in compare.items()if section=='all' or school(name)==section or (section=='joint+warm'and school(name)in ('warm-start','joint'))}
        if not target:continue
        b=np.concatenate([r[0]for r in target.values()],axis=1)
        y=np.concatenate([r[1]for r in target.values()],axis=1)
        d=y-b;byseed=d.mean(0)
        boots=byseed[rng.integers(len(byseed),size=(3000,len(byseed)))].mean(1)
        vals=defaultdict(list)
        for n,r in target.items():vals[cluster(n)].extend((r[1]-r[0]).mean(0).tolist())
        cc=np.asarray([sum(x)for x in vals.values()]);nc=np.asarray([len(x)for x in vals.values()])
        ix=rng.integers(len(cc),size=(4000,len(cc)));lo=cc[ix].sum(1)/nc[ix].sum(1)
        ci=lambda x: np.round(np.quantile(x,[.025,.975]),4).tolist()
        # The identical seed list is reused across partners, so also resample columns jointly.
        same=np.stack([(r[1]-r[0]).mean(0) for r in target.values()])
        ids=rng.integers(same.shape[1],size=(4000,same.shape[1]))
        by_shared_seed=same.mean(0)[ids].mean(1)
        oldtime=np.array([t for q in target.values() for t in q[2]['times']])
        newtime=np.array([t for q in target.values() for t in q[3]['times']])
        oldcpu=sum(r[2].get('cpu',0)for r in target.values())
        newcpu=sum(r[3].get('cpu',0)for r in target.values())
        peak=np.max([x[0]for r in target.values()for x in r[3]['times']])
        row=dict(count=int(b.size),coaches=len(vals),old=int(b.sum()),new=int(y.sum()),old_mean=round(float(b.mean()),5),new_mean=round(float(y.mean()),5),
          delta=round(float(d.mean()),5),sides=np.round(d.mean(1),5).tolist(),ci_seed=ci(boots),ci_coach=ci(lo),
          ci_shared_seed=ci(by_shared_seed),
          old_agent_batch=round(float(oldtime[:,1].mean()/400),7),new_agent_batch=round(float(newtime[:,1].mean()/400),7),
          old_peak=round(float(oldtime[:,0].max()),6),
          wins=int((d>0).sum()),loss=int((d<0).sum()),old_zeros=int((b==0).sum()),new_zeros=int((y==0).sum()),
          old_cpu=round(oldcpu,3),new_cpu=round(newcpu,3),peak=round(float(peak),5))
        report[section]=row
        print(section,row['count'],row['old_mean'],row['new_mean'],row['delta'],row['sides'],row['ci_seed'],row['ci_coach'],row['old_zeros'],row['new_zeros'],row['new_cpu'])
    detail=[]
    for n,(b,y,u,v)in compare.items():
        hits=[d.get('kind','default')for d in v['debug']]
        detail.append(dict(name=n,old=b.tolist(),new=y.tolist(),seeds=u['seeds'],diff=int(y.sum()-b.sum()),routes=dict(Counter(hits))))
    if output:save(output,dict(name=root,tag=tag,summary=report,details=detail))
    return report
if __name__=='__main__':
    guard(4200);paired(*sys.argv[1:])


