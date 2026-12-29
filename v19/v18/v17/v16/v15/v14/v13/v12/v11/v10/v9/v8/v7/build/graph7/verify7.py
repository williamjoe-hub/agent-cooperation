"""Rebuild selected weights and compare every array and trajectory digest to the frozen submission."""
from train import R,D,S,np,json
from hashlib import sha256
from pathlib import Path
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def same(src,dst):
    with np.load(src) as a,np.load(dst) as b:
        assert sorted(a.files)==sorted(b.files)
        for n in a.files:
            assert a[n].dtype==b[n].dtype and np.array_equal(a[n],b[n]), (src,dst,n)
def audit():
    with np.load(D/'gate.npz') as a,np.load(R/'src/gate.npz') as b:
        assert sorted(set(a.files)-set(b.files))==['selected7']
        assert set(b.files)<=set(a.files)
        chosen=a['selected7'].tolist()
        for n in b.files:
            x=b[n].copy()
            if n=='enabled':x[chosen]=True
            assert np.array_equal(a[n],x)
    picked=json.loads((D/'selection.json').read_bytes())['picked']
    with np.load(D/'values.npz') as a,np.load(R/'src/values.npz') as b:
        assert sorted(a.files)==sorted(b.files)
        for i in range(len(S)):
            tag=picked[str(i)] if i in chosen else None
            if tag is not None:
                with np.load(D/f'{tag}-{i}.npz') as candidate:
                    for t in ('board','a','q','key'):
                        assert np.array_equal(candidate[t],a[t+str(i)])
            else:
                for t in ('board','a','q','key'):assert np.array_equal(b[t+str(i)],a[t+str(i)])
            assert np.array_equal(a['board'+str(i)],b['board'+str(i)])
            action=a['a'+str(i)]; q=a['q'+str(i)]; keys=a['key'+str(i)]
            assert action.shape==q.shape==keys.shape and np.all(action<6)
            assert np.isfinite(q).all() and np.all(q>0) and np.all(keys[1:]>keys[:-1])
    files=sorted(f for name in ('roll','extraq','style6') for f in (R/'logs').glob(name+'-*.json.gz'))
    assert len(files)==52
    total=0
    for f in files:
        import gzip
        total+=len(json.loads(gzip.open(f).read())['episodes'])
    assert total==5688
    result=dict(selected=chosen,total_episodes=total,trajectories={p.name:digest(p) for p in files},outputs={k:digest(D/k) for k in ('values.npz','gate.npz')},source={k:digest(R/'src'/k) for k in ('dyna.cpp','reaction.cpp','search.cpp')})
    rec=D/'audit.json'
    if rec.exists():
        original=json.loads(rec.read_bytes())
        assert original['trajectories']==result['trajectories'] and original['source']==result['source']
        if original['outputs']!=result['outputs']:
            for n in ('values.npz','gate.npz'):same(D/n,D.parents[1]/'src'/n)
    else:rec.write_text(json.dumps(result,indent=2))
    print("verified",result['selected'],result['outputs'])
if __name__=='__main__':audit()

