"""Paired public map 9 evaluation. Resample whole training partners for interval estimates."""
from assay import D,PG,WARM,CHECK,GARDEN,RULE,BC,RESERVE,read,save,sha
import sys,numpy as np
APPETIZERS=('amber','delta','lagoon','opal','kiwi','lime','slate','bronze','quartz')
SAMPLED=('scratch-0-64','scratch-1-96','scratch-2-32','scratch-2-96','wide-3-120','wide-4-104')
SETS={'garden':GARDEN,'check':CHECK,'warm':WARM,'holdwarm':CHECK+GARDEN,'rules':RULE,
      'reserve':RESERVE,'distance':RESERVE[::3],'pose':RESERVE[1::3],'direct':RESERVE[2::3],
      'sampled':SAMPLED,'bc':BC,'troupe':RULE+APPETIZERS,'devbc':APPETIZERS}
def summarize(rows,pairs):
    avg=rows.mean((0,2,3));sd=rows.std((0,2,3))
    z=(rows==0).sum((0,2,3))
    n=rows.shape[0]*rows.shape[2]*rows.shape[3]
    data=dict(n=n,orders=rows.sum((0,2,3)).tolist(),mean=avg.round(5).tolist(),sd=sd.round(5).tolist(),
              roles=rows.mean((0,3)).round(5).tolist(),zero=z.tolist())
    for j,k in pairs:
        d=rows[:,j]-rows[:,k]
        out={'difference':round(float(d.mean()),5),'win':int(np.sum(d>0)),
             'tie':int(np.sum(d==0)),'loss':int(np.sum(d<0))}
        partners=d.mean((1,2))
        out['by_partner']=[int(np.sum(partners>0)),int(np.sum(partners==0)),int(np.sum(partners<0))]
        if len(partners)>=5:
            a=np.random.default_rng(25717).choice(partners,(50000,len(partners)),replace=True)
            low,high=np.quantile(a.mean(1),[.025,.975])
            out['cluster_interval']=[round(float(low),5),round(float(high),5)]
        data[f'diff_{j}_{k}']=out
    return data

def report(tag,group,modes):
    names=SETS[group]if group in SETS else group.split(',')
    rows=[];peers={};versions={};times=[];hashes={}
    pairs=[(len(modes)-1,j)for j in range(len(modes)-1)]
    if len(modes)>2:pairs+=[(1,0)]
    profile=None
    for name in names:
        files=[D/tag/(name+'-'+mode+'.json')for mode in modes]
        assert D in files[0].resolve().parents
        tests=[read(f)for f in files]
        for f,mode,a in zip(files,modes,tests):
            assert a['roles']==[0,1]and a['seeds']==tests[0]['seeds']
            assert a['version']==versions.setdefault(mode,a['version'])
            hashes[f.name]=sha(f)
        if profile is None:profile=tests[0]['seeds']
        assert profile==tests[0]['seeds']
        x=np.asarray([a['orders']for a in tests]).reshape(len(modes),2,-1)
        peers[name]=summarize(x[None],pairs)
        rows.append(x)
        times.append([a['times']for a in tests])
        print(name,len(profile)*2,peers[name]['orders'],peers[name]['zero'])
    stats=summarize(np.asarray(rows),pairs)
    stats.update(group=group,modes=modes,versions=versions,seeds=profile)
    timing=np.asarray(times)
    stats['seconds_max']=timing.max((0,2)).round(6).tolist()
    stats['seconds_mean']=timing.mean((0,2)).round(6).tolist()
    print('summary',group,stats['n'],modes,stats['orders'],stats['mean'],stats['zero'])
    print('roles',stats['roles'])
    for j,k in pairs:print('paired',modes[j],modes[k],stats[f'diff_{j}_{k}'])
    print('seconds max [condition,batch]',stats['seconds_max'])
    if len(group)<28:
        save(D/tag/('comparison-'+group+'.json'),dict(summary=stats,peers=peers,files=hashes))
    return stats
if __name__=='__main__':
    report(sys.argv[1],sys.argv[2],sys.argv[3:]or['base','delta','supper'])
