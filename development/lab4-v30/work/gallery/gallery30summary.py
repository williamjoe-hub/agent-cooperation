"""Pair score, changed start times and leave-one-peer-out sensitivity for screening only."""
from pathlib import Path
import numpy as np,sys
root=Path(__file__).resolve().parent/'coach'
def analyze(name,sort=0,limit=14):
    dirs=[d for d in sorted(root.glob(name+'_*')) if (d/'v0.npy').exists()]
    if not dirs:return
    rows=[];cases=None;groups=[];feedback=[]
    for d in dirs:
        f=np.load(d/'roster.npz')
        valid={int(r.stem[1:])for r in d.glob('v*.npy')}
        cases=cases&valid if cases else valid
        groups.append(f['g']);feedback.append(f['names'])
        rows.append(np.load(d/'v0.npy'))
    peers=np.concatenate(feedback)
    g=np.concatenate(groups)
    labels=['ppo','mid','fresh','freshmid','steadybc','pg','cold','early','steady','steadyhalf']
    labels=[k for k in labels if k in set(g)]
    baseline=np.vstack(rows)
    print(len(cases),'variants',len(g),'eligible games',len(set(peers)),'peers',labels)
    print('mode','delta','last margin','touched','wins/loss by peer','any peer out','slices')
    table=[]
    for cfg in sorted(cases):
        sample=np.vstack([np.load(d/f'v{cfg}.npy')for d in dirs])
        delta=sample[:,0]-baseline[:,0]
        crossed=(sample[:,1]>0)
        if not np.any(crossed):continue
        margin=delta*48+baseline[:,6]-sample[:,6]
        groupdelta=[int(delta[g==k].sum())for k in labels]
        gaps=np.array([delta[peers==q].sum()for q in sorted(set(peers))])
        total=int(delta.sum())
        low=int(total-gaps.max())
        pos,neg=np.sum(gaps>0),np.sum(gaps<0)
        table.append((cfg,total,int(margin.sum()),int(crossed.sum()),int(pos),int(neg),low,groupdelta))
    table.sort(key=lambda row:row[(1,2,6,3)[sort]],reverse=True)
    for row in table[:limit]:print(*row)
if __name__=='__main__':analyze(sys.argv[1],*map(int,sys.argv[2:]))

