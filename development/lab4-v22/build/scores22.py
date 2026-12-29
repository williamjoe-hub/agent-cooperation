"""Compute map-family-balanced scores on matched episodes, with paired uncertainty."""
from lab22 import *
from copy import deepcopy
from collections import Counter
import evaluate as ev
def rowkeys(m,i,suite):
    people=(('delta','kiwi','bronze') if i<10 else ('kiwi','bronze')) if suite=='fresh' else (('balanced','patient','glow') if i<10 else ('balanced','delivery'))
    cfg=ev.seed_config((1339807 if suite=='fresh' else 1361099)+i,m)
    for p,role in [('self',-1)]+[(n,k) for n in people for k in (0,1)]:
        yield dict(map=m['id'],family=m['family'],split=m['split'],policy='final',partner=p,role=role,**cfg)
def score(suite,rev=False):
    current=R/"revised/src" if rev else R/"src"
    tag="revised-" if rev else "src-"
    if rev=='release':current=R/'release/src';tag='release-'
    curr=read(R/'logs'/(tag+suite+'.json'))
    ref=read(R/'logs'/('base-'+suite+'.json'))
    assert ref['archive']==freeze(R/'base') and curr['archive']==freeze(current)
    assert ref['maps']==curr['maps']
    if suite in ('fresh','mix'):
        assert ref['maps']==(read(D/'design.json')['maps'] if suite=='fresh' else public()+[dict(generate(f,s),split='new') for f in FAMILIES for s in (9215891,9215892)])
        for k in ('script','design','partners','arena','eval'):assert ref[k]==curr[k]
    assert curr['script']==sha(D/'run22.py') and curr['design']==sha(D/'design.json')
    blocks=[r for i,m in enumerate(ref['maps']) for r in rowkeys(m,i,suite)]
    assert len(blocks)==len(curr['rows'])==len(ref['rows'])==120
    rng=np.random.default_rng(8063)
    draws={m['id']:np.vstack([np.arange(16),rng.integers(16,size=(4000,16))]) for m in ref['maps']}
    counts=Counter((m['family'],m['split']) for m in ref['maps'])
    weights=[];raw=[]
    for cfg,a,b in zip(blocks,ref['rows'],curr['rows'],strict=True):
        assert all(a[k]==b[k]==v for k,v in cfg.items())
        assert all(len(r['orders'])==16 and np.mean(r['orders'])==r['mean'] for r in (a,b))
        assert all(type(x)==int and x>=0 for x in b['orders'])
        raw.append((a['orders'],b['orders']))
        mass=1/(35*counts[cfg['family'],cfg['split']])
        w=(2 if cfg['role']==-1 else .5) if cfg['split']=='public' else (1 if cfg['role']==-1 else .25)
        weights.append(mass*w)
    assert np.isclose(sum(weights),1)
    x=np.array(raw)
    v=np.stack([r[:,draws[c['map']]].mean(axis=2) for r,c in zip(x,blocks)])
    def stat(ids):
        y=np.average(v[ids],axis=0,weights=np.array(weights)[ids])
        a,b=y[:,0]
        d=x[ids,1]-x[ids,0]
        return dict(base=float(a),v22=float(b),delta=float(b-a),ci=np.quantile(y[1,1:]-y[0,1:],[.025,.975]).tolist(),
                    n=d.size,wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),net=int(d.sum()),
                    zeros=[int((x[ids,i]==0).sum()) for i in (0,1)])
    def macros(ids):
        c=[i for i in ids if blocks[i]['role']!=-1]
        s=[i for i in ids if blocks[i]['role']==-1]
        return dict(own=stat(s),cross=stat(c),combined=stat(ids),
                 roles={str(k):stat([i for i in c if blocks[i]['role']==k]) for k in (0,1)},
                 partner={n:dict(**stat([i for i in c if blocks[i]['partner']==n]),roles={str(k):stat([i for i in c if blocks[i]['partner']==n and blocks[i]['role']==k]) for k in (0,1)}) for n in sorted({blocks[i]['partner'] for i in c})})
    out={'b':stat(list(range(120))),'archive':curr['archive'],'baseline':ref['archive'],'suite':suite}
    for sec in ['public','new']:
        sub=[i for i,r in enumerate(blocks) if r['split']==sec]
        out[sec]=macros(sub)
        out[sec]['families']={f:macros([i for i in sub if blocks[i]['family']==f]) for f in FAMILIES}
        out[sec]['maps']={m['id']:macros([i for i in sub if blocks[i]['map']==m['id']]) for m in ref['maps'] if m['split']==sec}
    for col in ['base','v22']:
        p,t=out['public'],out['new']
        assert abs(out['b'][col]-(2*p['own'][col]+3*p['cross'][col]+t['own'][col]+t['cross'][col])/7)<1.e-9

    out['timing']={k:max(r[k] for r in curr['rows']) for k in ['act_seconds','init_seconds','max_batch_seconds']}
    out['timing']['warnings']=[(r['map'],r['partner'],r['role']) for r in curr['rows'] if r['act_seconds']>120 or r['init_seconds']>30 or r['max_batch_seconds']>5]
    out['timing']['wall']=curr.get('wall')
    out['timing']['sum']=sum(curr['seconds'])
    print(suite,'score',out['b'])
    print(suite,'time',out['timing'])
    for sec in ['public','new']:
        print(sec,{k:round(v['delta'],4) for k,v in out[sec].items() if k in ('own','cross','combined')},{k:round(v['delta'],4) for k,v in out[sec]['partner'].items()})
    return out
if __name__=='__main__':
    rev='--stage'in sys.argv
    if '--release' in sys.argv:rev='release'
    save(R/('release/logs/summary.json' if rev=='release' else 'revised/logs/summary.json' if rev else 'logs/summary.json'),{key:score(key,rev) for key in ('fresh','mix')})


