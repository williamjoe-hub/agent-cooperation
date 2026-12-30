"""Audit tradeoffs in changing the policy after the existing within-round handoff test."""
from common29 import *
from world29 import terrain
sys.path.insert(0,str(BASE/'src'))
from tell26 import Tell,TIMES
from core import kitchen
from track25 import Track
from dynamics import initial,step
from dockplus26 import route
from types import SimpleNamespace as box
from bay26 import arrangement
def trace(k,i,x):
    w=Track()
    observer=Tell()
    ctl=box(observer=observer);e=box(k=k,role=i)
    actor,partner=map(int,x[0,:2])
    z=((partner,actor)if i else(actor,partner))+(1,1,(23,23),())
    for t in range(TIMES[-1]+1):
        assert z[i]==x[t,0]
        w.observe(k,z,i,t)
        observer.update(k,z,i,t,w)
        if t in TIMES and not x[t-1,18] and route(ctl,w,e,z,t,BASE/'src'/'inlet26_tell.npz',2):
            r,b,p=ctl.vote
            return t,float(r),float(b),float(p),w.moved,w.fed,w.plated,w.fetched,w.nochange,w.dry,min(w.bad)
        u,v=map(int,x[t,6:8]);w.last=u
        z=step(k,z,*((v,u)if i else(u,v)))[0]
    return -1,0,0,0,0,0,0,0,0,0,0
def main(pool):
    records=[]
    root=WORK/'studies'/pool
    for f in (root/'gale+berthtest29+3850+1750+same').glob('*.json'):
        ref=root/'gale'/f.name
        x=read(ref);y=read(f)
        if x['family']!='handoff':continue
        spec=terrain(x['m']);k=kitchen(initial(spec,67))
        dif=np.array(y['orders'])-np.array(x['orders'])
        h=np.load(ref.with_suffix('.npz'))['tr']
        assert x['seeds']==y['seeds']
        for i,block in enumerate(h):
            for a,b in enumerate(block):
                supplier=int(b[0,0]//4%k.w<k.w//2)
                t,r,g,p,*features=trace(k,i,b)
                if t<0:assert dif[i,a]==0
                records.append([x['m'],x['group'],x['name'],i,a,supplier,t,p,int(dif[i,a]),*features])
    save(root/'at.json',records)
    print(pool,len(records))
if __name__=='__main__':
    for pool in sys.argv[1:]:main(pool)

