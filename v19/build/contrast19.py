"""Paired deltas with map-level resampling for transfer and separate fresh partner runs."""
from lab19 import *
from collections import defaultdict
def pairs():
    transfer=[]
    for name in ('hold','outside'):
        x,y=[read(R/'logs'/f'{name}-{suffix}.json') for suffix in ('base','src')]
        assert x['archive']==freeze(R/'base') and y['archive']==freeze(R/'src')
        for l,r,spec in zip(x['rows'],y['rows'],x['maps'],strict=True):
            assert all(l[key]==r[key] for key in ('map','peer','seed','family'))
            transfer.append((l['family'],l['peer'],spec['map_hash'],l['counts'],r['counts']))
    pg=[]
    for name in ('','trial-','outside-','blind-','reserve-','final-'):
        a,b=[read(D/'validation'/f'{name}v{v}.json') for v in (18,19)]
        assert a['archive']==freeze(R/'base') and b['archive']==freeze(R/'src')
        for l,r in zip(a.get('raw',a.get('rows')),b.get('raw',b.get('rows')),strict=True):
            assert all(l.get(key)==r.get(key) for key in ('trial','idx','seed','peer','weights'))
            pg.append((l['idx'],l.get('trial',0),l['seed'],*[ [q['orders'] for q in m['rows']] for m in [l,r]]))
    assert len({r[2]for r in transfer})==len(transfer)==80
    return pg,transfer

def stat(group,kind):
    raw=np.array([[l,r] for _,_,_,l,r in group])
    x,y=raw[:,0],raw[:,1]
    d=y-x
    rec=dict(n=int(d.size),orders=[int(x.sum()),int(y.sum())],zeros=[int((x==0).sum()),int((y==0).sum())],
        gain=int(d.sum()),delta=float(d.mean()),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),
        roles=d.sum((0,2)).tolist(),better=int((d.sum((1,2))>0).sum()),worse=int((d.sum((1,2))<0).sum()))
    if kind=='transfer':
        rng=np.random.default_rng(593208)
        parts=[]
        for fam in sorted(set(k[0]for k in group)):
            ix=[i for i,z in enumerate(group)if z[0]==fam]
            b=d[ix].mean((1,2))
            parts.append(rng.choice(b,(20000,len(ix)),replace=True).mean(1))
        rec['map_ci']=np.quantile(np.mean(parts,0),[.025,.975]).tolist()
    return rec
def collect(data,kind):
    out={'all':stat(data,kind)}
    for f,pos in [('maps',0),('partners',1)]:
        out[f]={str(k):stat([g for g in data if g[pos]==k],kind)for k in sorted(set(z[pos]for z in data))}
    return out

if __name__=='__main__':
    pg,transfer=pairs()
    record={'archive':freeze(R/'src'),'baseline':freeze(R/'base'),'pg':collect(pg,'pg'),
            'blind':collect([x for x in pg if x[1] in (5,6)],'pg'),
            'transfer':collect(transfer,'transfer')}
    save(R/'logs/contrast.json',record)
    for name in ('pg','blind','transfer'):
        print(name,record[name]['all'])
        print({k:v['gain']for k,v in record[name]['maps'].items()})


