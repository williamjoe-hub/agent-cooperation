from setup30 import *
from pair30 import sources
from spot29 import terrain
sys.path[:0]=[str(src30('dory')),str(P)]
from dynamics import step,decode,encode,initial
from core import kitchen
from harvestwindow30 import service,forecast,compose,home,legs
from collections import defaultdict,Counter
import argparse
def state(k,row,i):
    poses=list(map(int,row[:2]));hand=list(map(int,row[2:4]))
    if i:poses=poses[::-1];hand=hand[::-1]
    items=tuple((int(v)%82,[3,5,9][int(v)//82]) for v in row[20:24]if v)
    return (*poses,*hand,tuple(map(int,row[4:4+len(k.pots)])),items)
def trials(tag,pool,maps,filterset=()):
    data=HOME/'studies'/pool/tag
    for f in sorted(data.glob('*.npz')):
        code=int(f.name.split('-')[0])
        if maps and code not in maps:continue
        z=read(f.with_suffix('.json'));m=z['m'];spec=terrain(m)
        if z['name'].startswith(('live64','live65','live66','live67','live70')):continue
        if filterset and z['group']not in filterset:continue
        k=kitchen(initial(spec,z['seeds'][0]))
        if k.bridge or len(k.pots)>2:continue
        group=z['group']
        with np.load(f)as u:batch=u['tr']
        yield f,z,k,batch
def analyze(a):
    budget(a.guard)
    stats=defaultdict(list)
    dt=time.time()
    for pool in a.pool:
        layout=None
        for f,z,k,batch in trials(a.tag,pool,a.maps,a.group):
            if z['m']!=layout:
                budget(a.reserve)
                layout=z['m']
                for fn in (legs,service,compose,home):fn.cache_clear()
            label=k0=(pool,str(layout)if pool in ('chalk','rust','stove')else z['family'],'rule'if z['group']=='rule'else'other')
            for i,x in enumerate(batch):
                for row in x:
                    best=hold=prev=free=hero=both=0
                    end=1+np.flatnonzero(row[:,10]).max(initial=-1)
                    if end<400:
                        for t in range(max(end,a.begin),400,2):
                            if row[t,18] or row[t,11]>4:continue
                            if not (row[t,4]<=20 or row[t,5]<=20) and t>=381 and row[t,2]!=9:continue
                            game=state(k,row[t],i)
                            n=400-t
                            d=forecast(k,game,i,n)
                            if d[0]<=n:
                                best+=1
                                if d[1]!=row[t,6]:prev+=1
                                if n-d[0]>=3:free+=1
                                if d[2]>=0 and game[4][d[2]]>20:hero+=1
                                if forecast(k,game,i,n,game[1-i]//4)[0]<=n:hold+=1
                            if forecast(k,game,1-i,n)[0]<=n:both+=1
                    stats[label].append([best>0,prev>0,free>0,hold>0,hero>0,both>0])
    for key,v in sorted(stats.items()):
        print(*key,len(v),np.sum(v,0).tolist(),flush=True)
    print('seconds',round(time.time()-dt,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tag');a.add_argument('pool',nargs='+')
    a.add_argument('--maps',nargs='+',type=int);a.add_argument('--group',nargs='+')
    for k,v in dict(guard=2320,reserve=1660,begin=335).items():a.add_argument('--'+k,type=int,default=v)
    analyze(a.parse_args())

