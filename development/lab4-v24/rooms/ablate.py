"""Report a post-selection ablation separately from the frozen holdout."""
from assay import D,R,read,save,sha
from tabulate import SETS,summarize
import sys,numpy as np

def report(group):
    names=SETS[group]
    rows=[];by={};files={}
    for n in names:
        paths=[D/'postcard'/(n+'-'+m+'.json')for m in ('base','delta','supper')]
        paths.append(D/'subtotal'/(n+'-nominal-raw-0.json'))
        data=[read(p)for p in paths]
        assert all(x['roles']==[0,1]and x['seeds']==data[0]['seeds']for x in data)
        files.update({p.relative_to(D).as_posix():sha(p)for p in paths})
        x=np.asarray([q['orders']for q in data]).reshape(4,2,-1)
        rows.append(x)
        by[n]=x.sum((1,2)).tolist()
        print(n,by[n])
    stats=summarize(np.asarray(rows),[(3,0),(3,1),(3,2)])
    print('ablation',group,stats['n'],stats['orders'],stats['mean'],stats['zero'])
    print('versus delta',stats['diff_3_1'])
    save(D/'subtotal'/('ablation-'+group+'.json'),dict(summary=stats,peers=by,files=files))
if __name__=='__main__':
    for g in sys.argv[1:]:report(g)
