from stress import D, BOARDS, PEERS
import sys,json
from collections import defaultdict
import numpy as np

tag=sys.argv[1] if len(sys.argv)>1 else 'run'
groups=defaultdict(list)
sha={10:set(),11:set()}
for board in BOARDS:
    for name in PEERS:
        files=[D/f'{tag}-{v}-{board}-{name}.json' for v in [10,11]]
        if not all(f.exists() for f in files):
            continue
        a,b=[json.loads(f.read_bytes()) for f in files]
        for r in (a,b):sha[r['v']].add(r['sha'])
        for x,y in zip(a['games'],b['games']):
            assert all(x[k]==y[k] for k in ('seed','role','noise','p'))
            pair=(x['score'],y['score'],x['stalled'],y['stalled'],x['peak'],y['peak'])
            for key in ['all','public' if board<10 else 'new',str(board),name,f'{board}-{name}','noise '+str(x['p']),'role '+str(x['role'])]:
                groups[key].append(pair)
assert all(len(v)<=1 for v in sha.values())
data=dict(complete=len(groups['all'])==len(BOARDS)*len(PEERS)*8,sha={v:list(d) for v,d in sha.items()},groups={})
for key,seq in groups.items():
    arr=np.array(seq)
    delta=arr[:,1]-arr[:,0]
    vals=arr[:,:4].sum(axis=0).astype(int)
    row=dict(n=len(seq),scores=vals[:2].tolist(),net=int(delta.sum()),mean=round(float(delta.mean()),4),
      wdl=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],
      frozen_steps=vals[2:].tolist(),peak=arr[:,4:].max(axis=0).round(4).tolist())
    if not key.startswith('role'):
        d=delta.reshape(-1,2,2 if key.startswith("noise") else 4).mean(axis=1).flatten()
        rng=np.random.default_rng(1145669)
        draws=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1)
        row['interval']=np.quantile(draws,[.025,.975]).round(4).tolist()
    data['groups'][key]=row
    if '-' not in key:print(key,row)
if data['complete']:
    differences=np.array(groups['all'])[:,1]-np.array(groups['all'])[:,0]
    tensor=differences.reshape(len(BOARDS),len(PEERS),2,4)
    paired=tensor.mean(axis=(1,2)).flatten()
    rng=np.random.default_rng(1145669)
    ci=np.quantile(paired[rng.integers(0,len(paired),(10000,len(paired)))].mean(axis=1),[.025,.975])
    data['shared_seed_interval']=ci.round(4).tolist()
    print('grouping both roles and all peers by layout and shared start',data['shared_seed_interval'])
(D/(tag+'-summary.json')).write_text(json.dumps(data,indent=2))




