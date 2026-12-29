"""Paired per-partner effects and episode-clustered uncertainty for a serial benchmark."""
from observe import D,R,HARBOR,MARINA,RULE,WARM,MOSAIC,OYSTER,read,save,sha,version
from tabulate import SAMPLED,summarize
from venue import HOLD,CONFIG,ARMS,prepare
import numpy as np,sys
SETS=dict(harbor=HARBOR,marina=MARINA,sampled=SAMPLED,rules=RULE,mdist=MARINA[::3],
          mpose=MARINA[1::3],mdirect=MARINA[2::3],warm=WARM,mosaic=MOSAIC,oyster=OYSTER)
def collect(tag,group,modes=ARMS,formal=True):
    rows=[];times=[];files={};scores={};versions={}
    if formal:prepare()
    for name in SETS[group]:
        tests=[]
        for mode in modes:
            f=D/tag/(name+'-'+mode+'.json')
            obj=read(f)
            files[f.name]=sha(f)
            assert obj['roles']==[0,1]
            assert obj['version']==versions.setdefault(mode,obj['version'])
            if formal:
                assert obj['version']==version(mode,R/'candidates'/'delta'/'src')
                assert obj['seeds']==[CONFIG['initial']+j*CONFIG['stride']for j in range(CONFIG['episodes_per_role'])]
            if tests:assert tests[0]['seeds']==obj['seeds']
            tests.append(obj)
        x=np.asarray([t['orders']for t in tests],dtype=int).reshape(len(modes),2,-1)
        y=np.asarray([t['times']for t in tests])
        assert y.shape==(len(modes),2,2)
        rows.append(x);times.append(y)
        scores[name]=dict(orders=x.sum((1,2)).tolist(),zero=(x==0).sum((1,2)).tolist(),
                          calls=[sum(q.get('rescue',0)for q in t['calls'])for t in tests])
        if not formal:print(name,scores[name])
    pairs=[(j,k)for j in reversed(range(1,len(modes)))for k in reversed(range(j))]
    results=summarize(np.asarray(rows),pairs)
    peaks=np.asarray(times).max((0,2))
    assert peaks[-1,0]<120 and peaks[-1,1]<5
    results.update(arms=modes,seeds=tests[0]['seeds'],versions=versions,max_seconds=peaks.round(6).tolist())
    if formal:save(D/tag/('contrast-'+group+'.json'),dict(summary=results,peers=scores,files=files))
    print(group,results['n'],results['orders'],results['mean'],results['zero'])
    for j,k in pairs:
        print(modes[j],modes[k],results[f'diff_{j}_{k}'])
    print('condition and batch maximum seconds',results['max_seconds'])
    print('affected steps by arm',np.array([s['calls']for s in scores.values()]).sum(0).tolist(),flush=True)
    return results
if __name__=='__main__':
    if sys.argv[1]=='dev':collect(sys.argv[2],sys.argv[3],sys.argv[4:],False)
    else:
        for group in sys.argv[1:]:collect(HOLD,group)

