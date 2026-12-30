"""Retrospective diagnostic of missed deadlines, only on development trajectories."""
from spot29 import *
from dynamics import initial,step,encode
from core import kitchen
from rescue27 import direct
import collections
def getrows(pool,r):
    if pool=='dev':
        m,roster=getroster(pool,r)
        base=WORK/'studies'/'dev'/('gale'if m%5==3 else'islet')
    else:
        m=r
        base=WORK/'studies'/pool/'gale'
        if not any(base.glob(f'{r}-*.npz')):
            base=R27/'studies'/pool/('iris'if pool=='chalk'else'gale')
    return m,sorted(base.glob(f'{r}-*.npz'))
def unpack(raw,i,n):
    poses=tuple(map(int,raw[:2]))[::1-2*i]
    hands=tuple(map(int,raw[2:4]))[::1-2*i]
    c=raw[20:20+int(raw[11])]
    stock=tuple(sorted((int(y)%82,(3,5,9)[int(y)//82]) for y in c))
    return poses+hands+(tuple(map(int,raw[4:4+n])),stock)
def stats(pool,rs):
    board=collections.defaultdict(list)
    ticks=(385,379,373,367,361,355,349,343,337,331,325,319)
    detail={}
    for r in rs:
        m,files=getrows(pool,r)
        spec=terrain(m);k=kitchen(initial(spec,0))
        if k.bridge:continue
        start=time.perf_counter();groupby=collections.defaultdict(list)
        for f in files:
            report=read(f.with_suffix('.json'))
            g=report['group']
            if g in ('rule','rules','bc'):continue
            name=report['name']
            rows=np.load(f)['tr'].astype(int)
            for i in (0,1):
                for j,row in enumerate(rows[i]):
                    mask=[]
                    for t in ticks:
                        left=400-t
                        y=row[t]
                        z=unpack(y,i,len(k.pots))
                        deliver=((row[t:,2:4]==9)&(row[t:,8:10]==1)&np.isin(row[t:,16:18],k.goals)).sum(0)
                        dt,u=direct(k,z[i],z[2+i],z[4],z[5],-1)
                        empty=deliver.sum()==0
                        potential=empty and dt<=left
                        mismatch=potential and u!=y[6]
                        spare=potential and dt+4<=left
                        second=deliver.sum()==1 and deliver[1]==1 and dt<=left and (sum(p<=20 for p in z[4])>=2 or z[3-i]==9 or z[2+i]==9)
                        mask.append((empty,potential,mismatch,spare,second))
                    fields=np.array(mask,'i')
                    groupby[g].append(fields)
                    board[r if pool!='dev'else spec['family']].append(fields)
            budget(2900)
        for g,ls in groupby.items():
            a=np.array(ls);detail[f'{r}-{g}']=[len(a),a.sum(0).tolist(),a.max(1).sum(0).tolist()]
        print(r,m,spec['family'],len(files),round(time.perf_counter()-start,2),flush=True)
        retire(BASE/'src')
    groups={}
    for m,ls in board.items():
        a=np.array(ls);x=a.sum(0)
        groups[m]=[len(a),x.tolist(),a.max(1).sum(0).tolist()]
        print(m,len(a),a.max(1).sum(0).tolist(),'left',x[:,1].tolist(),flush=True)
    save(WORK/'logs'/f'slack-{pool}.json',dict(ticks=ticks,summary=groups,details=detail))
if __name__=='__main__':
    for pool in sys.argv[1:]:
        stats(pool,range(40 if pool=='dev'else 10))

