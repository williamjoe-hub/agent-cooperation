"""Keep only new, collision-checked openings, with each start replayed to the last meal."""
from exhaust29 import *
from coord import load_library
from functools import lru_cache
@lru_cache(50)
def trace_file(stem):
    return (OUT/(stem+'.out')).read_text('ascii').splitlines()
def build(m,out,idx):
    spec=public()[m];k=kitchen(initial(spec,1))
    goal={5:13,7:15}[m]
    groups={}
    for u,v,stem,j,due in read(OUT/f'extra{m}.json'):
        line=trace_file(stem)[j].split()
        a=tuple(divmod(ord(c)-48,6)for c in line[-1])
        times=[]
        z=(u,v,1,1,(23,23),())
        for t,(x,y)in enumerate(a):
            z,r=step(k,z,x,y)
            times.extend([t+1]*r)
        assert len(times)>=goal and times[-1]==int(due)<=400
        loc=tuple(p if next(w[i]for w in a if w[i]!=4)==5 else -p//4 for i,p in enumerate((u,v)))
        groups.setdefault((stem,j),([u,v],times,a))
    print('starts',m,len(groups))
    size=len(groups)
    pos=np.zeros((size,2),'i2')
    times=np.full((size,30),999,'i2')
    actions=np.full((size,400),28,'u1')
    for j,(s,seq,a) in enumerate(groups.values()):
        pos[j]=s;times[j,:len(seq)]=seq;actions[j,:len(a)]=[6*x+y for x,y in a]
    for key,d in [('poses',pos),('orders',times),('move',actions),('board',np.asarray(initial(spec,1)['objects'],'i2'))]:
        out[key+str(idx)]=d
def check(archive,m):
    spec=public()[m];items=initial(spec,1);k=kitchen(items)
    pool=load_library(archive)[tuple(map(tuple,items['objects']))]
    target={5:13,7:15}[m]
    total=0;diff=0
    seen=set()
    for u,v,stem,j,due in read(OUT/f'extra{m}.json'):
        start=(u,v,1,1,(23,23),())
        path=connect(k,start,pool)
        assert path and len(path)<=400
        z=start
        score=0
        for a,y in path:
            z,r=step(k,z,a,y)
            score+=r
        assert score>=target
        seen.add((u,v));total+=1
    assert total==len(seen)
    return total
if __name__=='__main__':
    archive=OUT/'anchors29.npz';data={}
    for i,m in enumerate((5,7)):build(m,data,i)
    np.savez_compressed(archive,**data)
    record=dict(replay={m:check(archive,m)for m in (5,7)},archive=sha(archive))
    print(record)
    save(OUT/'anchors29.json',record)
