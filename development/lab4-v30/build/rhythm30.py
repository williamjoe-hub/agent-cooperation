"""Profile work splits and inactivity in development games, using paired logs only."""
from setup30 import *
import collections,sys
from pair30 import sources
def samples(m,ds='chalk'):
    root=sources(ds,'islet',m)
    assert root
    grid=public()[m]['grid']
    board=''.join(grid)
    for f in sorted(root.glob(str(m)+'-*.npz')):
        name=f.stem[len(str(m))+1:];g=read(f.with_suffix('.json'))['group']
        with np.load(f)as p:x=p['tr']
        for i,row in enumerate(x):
            for j,z in enumerate(row):
                yield g,name,i,j,z,board
def summary(z,i,board):
    s=np.array(list(board));q=z[:,16+i];hand=z[:,2+i];moved=z[:,8+i]
    event=(hand!=moved)
    income=(hand==3)&event&(s[q]=='P');plate=(hand==5)&event&(s[q]=='P')
    sold=(hand==9)&event&(s[q]=='X')
    cache=(s[q]=='W')&event
    idle=(z[:,14+i]>0)&~event
    dry=int(np.diff(np.r_[-1,np.flatnonzero(income|plate|sold),399]).max())-1
    return np.array([income.sum(),plate.sum(),sold.sum(),cache.sum(),z[:,12+i].sum(),idle.sum(),dry])
def rhythm(m,ds='chalk',peers=False):
    lines=collections.defaultdict(list)
    for g,k,i,j,z,board in samples(m,ds):
        code=collections.Counter(z[30:,19]).most_common(1)[0][0]
        t=np.flatnonzero(z[:,10]>0)
        dry=int(np.diff(np.r_[-1,t,399]).max())-1
        work=summary(z,0,board);mate=summary(z,1,board)
        lines[(g,k if peers else int(code))].append([z[:,10].sum(),dry,*work,*mate])
    print(m,ds,'group channel n orders longest-gap  input plates sold stock jams idle longest-lull')
    for (g,k),rows in sorted(lines.items()):
        if len(rows)<9 and not peers:continue
        v=np.mean(rows,axis=0)
        print(g,k,len(rows),'%.2f %.0f '%tuple(v[:2]),*[' '.join(('%4.1f'%u if j<4 else '%3.0f'%u)for j,u in enumerate(r))for r in [v[2:9],v[9:]]])
def events(m,ds,g,idx):
    rows=sorted([r for r in samples(m,ds)if r[0]==g],key=lambda row:row[4][:,10].sum())
    _,k,i,j,z,board=rows[idx]
    print(m,k,i,j,z[:,10].sum())
    for i in [0,1]:
        cells=[]
        for t,row in enumerate(z):
            u=row[16+i]
            if row[2+i]!=row[8+i]:cells.append(f'{t}{board[u]}{u}'+('..o.p...s'[row[8+i]-1] if row[8+i]in(1,3,5,9) else '?'))
        print(i,' '.join(cells))
if __name__=='__main__':
    if sys.argv[1]=='events':
        events(int(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]))
    else:
        for m in sys.argv[1:]:rhythm(int(m))
