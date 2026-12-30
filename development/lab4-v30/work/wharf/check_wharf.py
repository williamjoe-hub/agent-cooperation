"""Static cross-check of the deployed module and all saved paired results; no rollouts."""
from runner import B, HERE, setup30 as s
import hashlib, sys
import numpy as np
from collections import defaultdict
sys.path.insert(0,str(s.src30('islet')))
import wharf30 as w
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    test=HERE/'wharfTest.py'
    source=HERE/'wharf30.py'
    assert test.read_text('utf-8-sig').split('# Local benchmark adapter only.')[0].rstrip()==source.read_text('utf-8-sig').rstrip()
    w.TABLE=B/'wharf30_swift.npz'
    meta=s.read(w.TABLE.with_suffix('.json'))
    assert digest(w.TABLE)==meta['archive']=='28e7210e128ff409fc0667d4da927d73ec77b25df023ad2743ed2367a893a9e5'
    si,qi,nv,nt,pow3,layers,keys,actions=w.load()
    assert len(keys)==len(actions)==meta['entries']
    assert np.all(keys[1:]>keys[:-1]) and int(actions.max())<=5
    assert dict(pow3)=={7:1,12:3,17:9} and nt==23*23*27
    left={k:j for j,k in enumerate(si)if k>=0}
    right={k:j for j,k in enumerate(qi)if k>=0}
    assert all(q//4%5==1 for q in left.values())and all(q//4%5==3 for q in right.values())
    states=len(left)*len(right)*nt*16
    assert states==32908032 and all(l%states==0 for l in layers)
    step={layers[400-i]//states:i for i in range(400)}
    print('table sha',digest(w.TABLE),'deploy',digest(source),'hook',digest(test))
    hist=defaultdict(int)
    for n,key in enumerate(keys.tolist()):
        layer,u=divmod(key,states)
        row,code=divmod(u,nt)
        pose,hand=divmod(row,16)
        own,other=divmod(pose,nv)
        sa,sb=left[own],right[other]
        a,b=divmod(hand,4)
        ha,hb=(1,3,5,9)[a],(1,3,5,9)[b]
        code,p=divmod(code,23)
        stock,q=divmod(code,23)
        racks=tuple((c,1+2*item) for r,c in enumerate((7,12,17)) if (item:=stock//(3**r)%3))
        pots=(p+(p>=20),q+(q>=20))
        role=n&1
        z=(*( (sb,sa,hb,ha) if role else (sa,sb,ha,hb) ),pots,racks)
        assert w.answer(z,role,step[layer])==int(actions[n])
        assert w.answer(z,role^1,step[layer]) is None
        hist[layer]+=1
    print('valid keys',len(keys),'states',states,'layers',dict(hist))
    root=B.parent/'studies'/'chalk'
    g=defaultdict(list)
    for f in sorted((root/'islet+wharfTest+relief').glob('2-*.json')):
        ref=s.read(root/'islet'/f.name)
        d=s.read(f)
        assert digest(test) in d['cfg']['agent']
        assert ref['seeds']==d['seeds'] and all(ref['cfg'][k]==d['cfg'][k]for k in ('peer','n','engine','map','seed'))
        a,b=(np.asarray(x['orders']).ravel() for x in (ref,d))
        with np.load((root/'islet'/f.name).with_suffix('.npz'),allow_pickle=False)as z:
            left=z['tr'].reshape(-1,400,24)[:,0,0]//4%5==1
        assert np.all(a[~left]==b[~left])
        g[d['group']].extend(zip(a,b))
    allresults=np.asarray(sum(g.values(),[]))
    assert len(allresults)==752 and int((allresults[:,1]-allresults[:,0]).sum())==22
    for k,rows in [*sorted(g.items()),('total',allresults)]:
        x,y=np.asarray(rows).T
        print(k,len(x),'orders',int(x.sum()),int(y.sum()),'delta',int((y-x).sum()),'avg',round(float(x.mean()),5),round(float(y.mean()),5),'win/loss',int((y>x).sum()),int((y<x).sum()),'zeros',int((x==0).sum()),int((y==0).sum()),'new',int(((y==0)&(x>0)).sum()),'min/max',int((y-x).min()),int((y-x).max()))
if __name__=='__main__':run()
