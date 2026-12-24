"""Make sure the last change affected only cross-play on new rings."""
from lab18 import *
from collections import Counter
def main():
    root=R/'logs'
    first=D/'ablation/second'
    sig=freeze(R/'src')
    manifest=read(root/'integration.json')
    previous=read(first/'integration.json')
    assert sig==manifest['archive']
    assert manifest['choices']==previous['choices']
    assert set(previous['regions'])-set(manifest['regions'])=={'1'}
    assert manifest['regions']['3']==previous['regions']['3']
    diff=[k for k,v in previous['files'].items() if v!=manifest['files'][k]]
    assert diff==['actors18.npz']
    groups=Counter()
    def compare(group,old,new,changed):
        x=np.asarray(old)
        y=np.asarray(new)
        assert x.shape==y.shape
        n=int(np.sum(x!=y))
        if not changed:assert not n,(group,n)
        groups[group]+=x.size
        groups['affected' if changed else 'protected']+=x.size
        groups['changed']+=n
    for t in ('fresh','mix'):
        a=read(first/f'src-{t}.json')
        b=read(root/f'src-{t}.json')
        assert b['archive']==sig and a['archive']==previous['archive']
        assert a['maps']==b['maps']
        for x,y in zip(a['rows'],b['rows'],strict=True):
            assert all(x[k]==y[k] for k in ('map','role','partner','split','family'))
            compare(t,x['orders'],y['orders'],x['split']=='new'and x['family']=='ring'and x['role']!=-1)
    for t in ('hold','outside','reserve'):
        a=read(first/f'{t}-src.json')
        b=read(root/f'{t}-src.json')
        assert b['archive']==sig and a['archive']==previous['archive']
        assert a['maps']==b['maps']
        for x,y in zip(a['rows'],b['rows'],strict=True):
            assert all(x[k]==y[k] for k in ('map','peer','seed','family'))
            compare('new maps',x['counts'],y['counts'],x['family']=='ring')
    for t in ('','trial-','outside-','blind-','reserve-'):
        a=read(first/f'pg-{t}v18.json')
        b=read(D/f'validation/{t}v18.json')
        assert b['archive']==sig and a['archive']==previous['archive']
        for x,y in zip(a.get('raw',a.get('rows')),b.get('raw',b.get('rows')),strict=True):
            assert all(x.get(k)==y.get(k)for k in ('idx','peer','trial','seed','weights'))
            compare('PG',[z['orders']for z in x['rows']],[z['orders']for z in y['rows']],False)
    print(groups)
    save(root/'guard.json',dict(archive=sig,previous=previous['archive'],counts=dict(groups)))
if __name__=='__main__':main()
