"""Diagnose m7 on public development trajectories."""
from common29 import *
import collections
sys.path.insert(0,str(BASE/'src'))
from dynamics import initial
from core import kitchen
k=kitchen(initial(public()[7],17))
def loadset(group='chalk',tag='gale'):
    base=WORK/'studies'/group/tag
    if not base.exists():base=R27/'studies'/group/tag
    rows=[]
    for path in sorted(base.glob('7-*.npz')):
        q=read(path.with_suffix('.json'))
        traces=np.load(path)['tr']
        for i,arr in enumerate(traces):
            for j,raw in enumerate(arr):rows.append((q['name'],q['group'],i,j,raw))
    return rows
def tr(name,i=0,j=0,pool='chalk',tag='gale'):
    return np.load(WORK/f'studies/{pool}/{tag}/7-{name}.npz')['tr'][i,j].astype(int)
def story(x,begin=0,count=120,allmoves=False):
    print('start',*list(x[0,:2]//4),'score',x[:,10].sum())
    for t,row in enumerate(x[begin:begin+count],begin):
        turns=[]
        for m in (0,1):
            if row[2+m]!=row[8+m]:
                turns.append(f'{"U"if not m else "p"}{row[2+m]}>{row[8+m]}@{row[16+m]}')
        if turns or allmoves:print(f'{t:03d} {row[0]//4:02d}{row[2]} {row[1]//4:02d}{row[3]} '+' '.join('UDRL.I'[a]for a in row[6:8]),' '.join(turns),row[4:6].tolist(),[int(d)for d in row[20:24]if d])
def scores(x):
    food=(x[:,2:4]==3)&(x[:,8:10]==1)
    serve=(x[:,2:4]==5)&(x[:,8:10]==9)
    y=x[:,:2]//4
    recent=(x[:,10]>0).nonzero()[0]
    d=np.diff(np.r_[-1,recent,399])
    return np.array([x[:,10].sum(),len(recent)and recent[0]+1 or 400,d[-1],np.mean(d[1:-1])if len(d)>2 else 400,d.max(),
        *((food&(x[:,16:18]==p)).sum(axis=0)[b]for p in (13,7)for b in (0,1)),
        *((serve&(x[:,16:18]==p)).sum(axis=0)[b]for p in (13,7)for b in (0,1)),
        *[(x[:,4+j]==0).sum()for j in range(2)],
        *x[:,12:14].sum(axis=0),*[(x[:,j]==x[:,j+8]).sum()for j in (2,3)],x[:,11].sum(),*[(x[:,j]==4).sum()for j in (6,7)],
        *((y[1:]==y[:-1]).sum(axis=0)),*[(x[:,j]==5).sum()for j in (2,3)],
    ],float)
def stats(rows):
    db=collections.defaultdict(list);types={}
    for nm,g,i,j,x in rows:
        db[nm].append(scores(x));types[nm]=g
    print('name group mean spread first last interval max | near/me peer far/me peer | served near/me peer far/me peer | time ready far near | blocks | stationary poses | dish steps')
    for nm in sorted(db,key=lambda n:np.mean(db[n],axis=0)[0]):
        x=np.array(db[nm]);v=x.mean(axis=0)
        print(f'{nm} {types[nm]} {v[0]:5.2f} {np.std(x[:,0]):.2f}',*[round(a,1)for a in v[1:13]],*[int(round(v[a]))for a in [13,14,15,16,22,23,24,25]])
if __name__=='__main__':
    budget(2900)
    print(k.pots,k.counters)
    stats(loadset())

