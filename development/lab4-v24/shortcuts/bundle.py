"""Compile legal two-chef schedule entries to the V22-S skill format."""
from replay import *
import numpy as np

def entry_key(row):
    (s,u),ds,p=row
    a,b=tuple(q if next((a[i]for a in p if a[i]!=4),4)==5 else -(q//4) for i,q in enumerate((s,u)))
    return a,b
def m7_entries(schedules):
    k=env(7);entries={}
    for spec in schedules:
        n,end,f,events=readtrail(spec)
        if n!=15 or end>400:continue
        assert f in(0,1)and events[0][0]==1
        ta,w,q=events[0]
        tb,_,r=next(e for e in events if e[1]!=w)
        ds=coord.distance(k,r)
        trials={}
        for z in sorted(ds,key=lambda x:(ds[x],x)):
            if ds[z]>=tb or z//4==q//4:continue
            if z//4 in trials and not (z!=r and trials[z//4]==r):continue
            starts=(q,z) if (f^w)==0 else(z,q)
            e=makeplan(7,(n,end,f,events),starts=[starts])
            if e is None:continue
            trials[z//4]=z
            key=entry_key(e)
            old=entries.get(key)
            if old is None or (end,sum(e[1]))<(len(old[2]),sum(old[1])):entries[key]=e
    return list(entries.values())

def coverage(k,row):
    a,b=entry_key(row)
    h=400-len(row[2])
    left=[s for s,d in coord.distance(k,a).items()if d<=h]
    right=[u for u,d in coord.distance(k,b).items()if d<=h]
    return {(s,u)for s in left for u in right if s//4!=u//4 and coord.route(k,(s,u),(a,b),h)is not None}

def minimize(rows):
    k=env(7)
    pool=[(r,coverage(k,r))for r in rows]
    goal=set().union(*(c for r,c in pool))
    need=set(goal)
    keep=[]
    while need:
        r,c=max(pool,key=lambda x:(len(x[1]&need),-len(x[0][2]),-sum(x[0][1])))
        assert need&c
        need-=c;keep.append((r,c))
    for j in reversed(range(len(keep))):
        if set().union(*(c for i,(r,c)in enumerate(keep)if i!=j))==goal:del keep[j]
    print('m7',len(rows),'candidates',len(keep),'selected',len(goal),'orientations',len({(s//4,u//4)for s,u in goal}),'position pairs')
    return [r for r,c in keep]

def export(destination,entries):
    data={}
    for j,(m,rows)in enumerate(entries.items()):
        assert rows
        data[f'board{j}']=np.asarray(dynamics.initial(M[m],0)['objects'],dtype=np.uint8)
        data[f'poses{j}']=np.asarray([v[0]for v in rows],dtype=np.uint16)
        data[f'orders{j}']=np.asarray([v[1]for v in rows],dtype=np.uint16)
        data[f'move{j}']=np.asarray([[6*a+b for a,b in v[2]]+[28]*(400-len(v[2]))for v in rows],dtype=np.uint8)
    np.savez_compressed(destination,**data)
    out=coord.load_library(destination)
    for m,rows in entries.items():
        g=tuple(map(tuple,dynamics.initial(M[m],0)['objects']))
        assert out[g]==tuple((entry_key(row),row[1],row[2])for row in rows)
        print('map',m,'library entries',len(out[g]),'targets',[(v[0],v[1][-1])for v in out[g]],flush=True)

def build():
    s=[Path(p)for p in ('good7.txt','same7.txt')]+sorted(Path('.').glob('start7_*.txt'))
    rows=m7_entries(s)
    keep=minimize(rows)
    right=[makeplan(9,readtrail(p))for p in ('new9.txt','right9.txt')]
    export('shortcuts24.npz',{7:keep,9:right})
    for m,rows in ((7,keep),(9,right)):
        Path(f'plans{m}.txt').write_text('\n'.join(packed(m,row)for row in rows)+'\n')
if __name__=='__main__':build()
