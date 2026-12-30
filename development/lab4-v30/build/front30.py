"""What could re-planning before the first commitment recover on novel layouts?
Development only. Search on the current board's geometry, never on the agent identity.
"""
from setup30 import *
from spot29 import getroster,terrain
import argparse,time,gc
sys.path[:0]=[str(P/'lean1'),str(src30('islet'))]
from core import kitchen
from dynamics import step,encode,initial
from packed25 import Factory
from pick2 import propose
from stock25 import choices
def assess(i,a):
    source=HOME/'studies/joint/dev/lean1'/f'{i}.json'
    if not source.is_file():return
    raw=read(source)
    dest=HOME/'studies/front'/a.label/f'{i}.json'
    if dest.exists():return
    budget(a.guard)
    m=raw['m'];layout=terrain(m);seed=raw['cfg']['seed']
    k=kitchen(initial(layout,33))
    starts=[]
    for j in range(raw['cfg']['n']):
        o=initial(layout,seed+m*18793+j*5167)
        if j%2:o['players'].reverse()
        z=encode(k,o);row=[]
        moves=[divmod(v,6)for v in raw['routes'][j]]
        hits=0
        for t,acts in enumerate(moves):
            if t in a.skip:row.append((t,z,hits,moves[t:]))
            z,r=step(k,z,*acts);hits+=r
        assert hits==len(raw['events'][j])
        starts.append((hits,row))
    result=[];seen=set()
    def configs():
        yield (),0
        yield from propose(k)
        if a.extra:
            by={h:[c for val,c,g,*o in choices(k)if g==h]for h in (1,2,3)}
            for tags in ('oo','ss','po','so','op','o','s','p','ooo','opp','sp'):
                d={};cur=[0]*4
                for ch in tags:
                    code='.ops'.index(ch)
                    if cur[code]>=len(by[code]):break
                    loc=by[code][cur[code]];cur[code]+=1
                    d[loc]=d.get(loc,0)|(1<<code)
                else:
                    yield tuple(sorted(d.items())),min(a.limit,len(d))
    for shelf,slots in configs():
        if (shelf,slots)in seen:continue
        seen.add((shelf,slots));budget(a.guard)
        now=time.perf_counter()
        net=Factory(k,dict(shelf),lag=a.lag,cap=a.cap,maxslots=slots)
        if net.n>64:continue
        net.expand(a.cap+1)
        closed=len(net.rank);tc=time.perf_counter()
        if net.closed and not net.failed:net.solve(31)
        stop=time.perf_counter()
        perf=np.zeros((len(starts),len(a.skip)),'i')
        if net.ready:
            for j,(score,arr)in enumerate(starts):
                for v,(t,z,count,moves)in enumerate(arr):
                    route=net.find(z,tuple(moves[:1]),400-t,score-count,limit=620)
                    if not route or len(route)>400-t:continue
                    served=count
                    for u,w in route:z,b=step(k,z,u,w);served+=b
                    perf[j,v]=max(0,served-score)
        row=dict(shelf=shelf,slots=slots,n=closed,ready=net.ready,build=round(tc-now,3),solve=round(stop-tc,3),find=round(time.perf_counter()-stop,3),gain=perf.tolist())
        result.append(row)
        del net;gc.collect()
    gains=np.array([x['gain']for x in result])
    data=dict(m=m,family=layout['family'],base=raw['score'],options=result,skip=a.skip,cap=a.cap,lag=a.lag,hash=sha(source))
    dest.parent.mkdir(parents=True,exist_ok=True);save(dest,data)
    print(i,m,data['family'],raw['score'],'n',len(result),'best',gains.max(0).sum(0),'cost',round(sum(u['build']+u['solve']for u in result),1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('label');ap.add_argument('--maps',type=int,nargs='+',default=list(range(40)))
    ap.add_argument('--guard',type=int,default=3770);ap.add_argument('--lag',type=int,default=0)
    ap.add_argument('--limit',type=int,default=2);ap.add_argument('--extra',action='store_true')
    ap.add_argument('--cap',type=int,default=520000)
    ap.add_argument('--skip',type=int,nargs='+',default=[0,2,5,8,13,20])
    a=ap.parse_args()
    for i in a.maps:assess(i,a)

