"""Within-round checks for the public partition."""
from common29 import *
sys.path.insert(0,str(BASE/'src'))
from handover29 import *
from core import kitchen
from dynamics import initial,step
def trace(k,i,x,m=8):
    w=Track()
    actor,partner=map(int,x[0,:2])
    z=((partner,actor)if i else(actor,partner))+(1,1,(23,23),())
    a=Quay(k,z,i);a.reader=Arrival()
    if not a.side:return []
    records=[]
    for t in range(70):
        assert z[i]==x[t,0]
        if t:a.note(z,w.last,t)
        w.observe(k,z,i,t)
        a.reader.watch(k,z,i,t,w.last)
        if t in (14,25,39,52,68) and not x[t-1,18]:
            r,b,p,g,c=a.reader.vote(k,z,i,t,m,bank(BASE/'src/fit25_arrival10.npz'))
            flag=allow(w,a,k,z,i,t,BASE/'src',4)
            records.append([t,min(w.bad),w.strong(6),w.dry,w.moved,w.fed,w.fetched,w.plated,*map(float,(r,b,p,g,c)),bool(flag)])
        u,v=map(int,x[t,6:8]);w.last=u
        z=step(k,z,*((v,u)if i else(u,v)))[0]
    return records
def main(pool):
    records=[]
    root=WORK/'studies'/pool
    for f in sorted((R27/'studies'/pool/'base').glob('8-*.npz')):
        raw=root/'gale'/f.name
        if not raw.is_file():raw=f
        x=read(raw.with_suffix('.json'))
        spec=public()[x['m']];k=kitchen(initial(spec,67))
        h=np.load(raw)['tr']
        for i,block in enumerate(h):
            for a,b in enumerate(block):
                result=trace(k,i,b)
                if result:records.append([x['m'],x['group'],x['name'],i,a,result])
    save(root/'supply.json',records)
    for g in sorted({r[1] for r in records}):
        vals=[a[-1] for a in records if a[1]==g]
        arr=np.array([v[-1] for v in vals])
        print(g,len(vals),sum(any(w[-1]for w in r)for r in vals),np.round(arr.mean(0),2))
        if g=='rule':print(np.array(vals[0]).round(2))
if __name__=='__main__':
    for pool in sys.argv[1:]:main(pool)

