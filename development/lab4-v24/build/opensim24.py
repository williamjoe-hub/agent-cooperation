"""Diagnostic high-scoring path generation against modal actions of rule partners."""
from lab24 import *
from trainrole24 import makeboard
from core import kitchen
from dynamics import initial,step
from cross import predict
import argparse,subprocess
def make(m,style,c):
    target=D/'openings'/c.label/f'{m}_{style}.json'
    if target.exists():return read(target)
    t=time.perf_counter();spec=public()[m]
    cmd=[D/'opening24.exe',c.width,c.n,style,c.all,c.shelves,c.tilt,c.passid,c.start]
    log=subprocess.run(list(map(str,cmd)),input=(makeboard(spec)+'\n').encode(),capture_output=True,check=True).stdout.decode().splitlines()
    k=kitchen(initial(spec,0));rows=[];errors=0
    for line in log:
        s,q,i,r,u,v,*times=line.split()
        i=int(i)
        z=(int(q),int(s),1,1,(23,)*len(k.pots),())if i else(int(s),int(q),1,1,(23,)*len(k.pots),())
        seq=[];start=z
        for ix,(a,b)in enumerate(zip(u,v)):
            y=predict(k,z,i^1,style);errors+=int(y!=int(b))
            z,d=step(k,z,*((int(b),int(a)) if i else(int(a),int(b))))
            seq.extend([ix+1]*d)
        assert list(map(int,times))==seq and int(r)==len(seq)
        rows.append(dict(start=start,role=i,orders=int(r),ours=u,theirs=v,times=seq))
    assert len(rows)==c.n
    data=dict(config=vars(c),m=m,style=style,seconds=time.perf_counter()-t,code=sha(D/'opening24.cpp'),errors=errors,rows=rows)
    save(target,data)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label');p.add_argument('maps',type=int,nargs='+')
    p.add_argument('--width',type=int,default=2400);p.add_argument('--n',type=int,default=6);p.add_argument('--start',type=int,default=5)
    p.add_argument('--all',type=int,default=1);p.add_argument('--shelves',type=int,default=3)
    p.add_argument('--passid',type=int,default=0);p.add_argument('--tilt',type=float,default=.00024)
    p.add_argument('--styles',type=int,nargs='+',default=[0,1,2])
    c=p.parse_args()
    for m in c.maps:
        for i in c.styles:
            a=make(m,i,c)
            scores=[r['orders']for r in a['rows']]
            print(c.label,m,i,round(np.mean(scores),2),scores,'err',a['errors'],'sec',round(a['seconds'],2),flush=True)

