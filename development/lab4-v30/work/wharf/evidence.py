from runner import B,setup30 as s
import sys,collections,numpy as np
src=s.src30('islet')
sys.path.insert(0,str(src))
from track25 import Track
from arrival25 import Arrival,bank
from core import kitchen
from dynamics import initial
from collections import defaultdict
k=kitchen(initial(s.public()[2],0))
rows=defaultdict(list)
def unpack(v,i):
    a,b,h,g,u,d=map(int,v[:6])
    return (*( (b,a,g,h) if i else (a,b,h,g) ),(u,d),tuple((int(c%82),(3,5,9)[c//82])for c in v[20:]if c))
if __name__=='__main__':
    for f in sorted((B.parent/'studies'/'chalk'/'islet').glob('2-*.json')):
        d=s.read(f)
        if d['group'] not in ('ppo','mid','hand','rule','bc'):continue
        with np.load(f.with_suffix('.npz'),allow_pickle=False)as tt:tr=tt['tr']
        for i,y in enumerate(tr):
            for uid,x in enumerate(y):
                if x[0,0]//4%5>=2:continue
                w=Track();a=Arrival()
                for t,v in enumerate(x[:53]):
                    z=unpack(v,i)
                    w.observe(k,z,i,t);a.watch(k,z,i,t,w.last)
                    if t in (25,39,52):
                        r,b,u,pg,cold=a.vote(k,z,i,t,2,bank(src/'fit25_arrival10.npz'))
                        rows[d['group'],t].append([w.other(),min(w.bad),w.sold,w.ready,w.fed,w.stats[1][5]+w.stats[1][6],w.moved,round(r+b,2),round(u,2),max(z[4])<=20, min(z[4])<=20])
                    w.last=int(v[6])
    for (g,t),x in sorted(rows.items()):
        a=np.asarray(x);oth,bad,sold,ready,fed,drop,moved,bc,pg,both,one=a.T
        mask=(oth>0)&(drop<=1)&(fed>=.107*t)&(bc<.25)&(moved>=.12*t)
        print(g,t,len(x),int(mask.sum()),'other',int(oth.sum()),'obs[l,h]',np.round(np.percentile(a,[20,80],axis=0),2).tolist())
