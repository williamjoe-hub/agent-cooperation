"""Average adjacent checkpoints descended from a shared partner-aware policy."""
from priority27 import *
TRIAL={
 1:('silica',[('plaid',2400),('plaidnext',900),('plaidnext',1500),('plaidnext',1800),('lunar',420)]),
 4:('redwood',[('wall',2700),('wall',1500),('wall',3000),('crane4',315),('ember',1400)]),
 6:('turquoise',[('oriel',1800),('orielnext',900),('orielnext',1500),('orielnext',1800),('orielnext',600)]),
 7:('lilac',[('carrot',1200),('carrot',2700),('carrotnext',1200),('shuttle',2100),('shuttle',875)]),
 9:('lucid',[('scout',2700),('zenith',210),('zenith',840),('comet',1400),('comet',2100)])}
MIX=[(0,1,2,3),(0,2),(0,1,3),(0,0,2,4),(0,0,1,1,2,3),(1,2,3),(0,3),(0,4)]
def create(m):
    folder=train27.ACT
    out,parents=TRIAL[m]
    dest=folder/out
    weights=[];spec=[]
    for name,step in parents:
        path=folder/name/f'net{step}.npz'
        record=read(path.parent/'current.json')
        assert sha(path)==record['checkpoints'][str(step)]
        spec.append((name,step,sha(path)))
        with np.load(path)as z:weights.append([z[k]for k in 'AaBbCc'])
    if dest.exists():
        desc=read(dest/'done.json')
        assert desc['parents']==json.loads(json.dumps(spec))
        return
    dest.mkdir()
    checks={}
    for i,idx in enumerate(MIX,1):
        data=[np.mean([weights[j][k]for j in idx],axis=0,dtype='d').astype('f')for k in range(6)]
        f=dest/f'net{i}.npz'
        np.savez_compressed(f,**dict(zip('AaBbCc',data)))
        checks[str(i)]=sha(f)
    desc=dict(parents=spec,config=dict(m=m,method=model(m)),mix=MIX,checkpoints=checks,script=sha(__file__))
    for k in ('current','done'):save(dest/(k+'.json'),desc)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):create(m)
