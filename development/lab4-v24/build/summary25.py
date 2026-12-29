from lab24 import *
from collections import defaultdict
def macro(s):
    ag=defaultdict(lambda:defaultdict(list))
    for q in (D/'macro/assessment'/s).glob('*.json'):
        v=read(q);m,group=q.stem.split('_');m=int(m)
        cat=(m-1000)%4 if m>=1000 else m
        bracket=(group,cat)
        if m>=1000:
            j=m-1000
            y=D/'frontier/runs/release-theta'/f'{j}_{group}_4_1724003.json'
            x=D/'frontier/runs/release-base'/y.name
            if not x.exists()or not y.exists():continue
            a,b=[np.array(read(path)['orders']).ravel() for path in [x,y]]
        else:
            a,b=[np.array(v[tag])for tag in ['base','theta']]
            if min(b)<0:continue
        for c in (bracket,(group,99)):
            d=ag[c];d['base'].extend(a);d['theta'].extend(b)
            for k,f in v['models'].items():d[k].extend(f['orders'])
    if not ag:return
    print(list(next(iter(ag.values())).keys()))
    for k,d in sorted(ag.items()):
        print(*k,len(d['base']),*[int(np.sum(q))for q in d.values()])
def games(src,tag='base'):
    keys=src.split(',')
    result=defaultdict(list)
    for p in sorted((D/'pressure'/keys[0]).glob('*.json')):
        m,peer=p.stem.split('_',1)
        if peer.startswith('pg24_')and int(peer[5:])>=31:cat='extra'
        elif peer in ['pg24_1','pg24_2','pg24_16','pg24_17']:cat='new'
        else:cat='fit'
        fs=[D/'pressure'/q/p.name for q in keys]
        if not all(f.is_file()for f in fs):continue
        vals=[read(s)for s in fs]
        if len({v['seed']for v in vals})>1:continue
        rows=[np.array(w['orders']).ravel() for w in vals]
        result[m,cat].append(np.array([np.array(vals[0]['ref']).ravel()]+rows))
    print('group n anchor',*keys)
    for k,v in sorted(result.items()):
        w=np.hstack(v);print(*k,w.shape[1],*map(int,w.sum(1)))
if __name__=='__main__':
    for g in sys.argv[1:]:
        if g.startswith('-'):games(g[1:])
        else:macro(g)
