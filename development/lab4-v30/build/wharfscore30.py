"""Paired rollout assessment of discretized policies. Development only."""
from setup30 import *
from oartrain30 import tr,locate,allowed
from pair30 import sources
from peers28 import file
import argparse,ctypes as c,zlib
ROOT=HOME/'tidal'
def load(path,m,keys=None):
    ref=read(path/'model.json'); k=ref['board']
    assert k['m']==m
    tick=sorted(map(int,ref['layers'])) if not keys else keys
    act=np.empty((len(tick),k['states']),'u1')
    for j,v in enumerate(tick):
        f=path/f'a{v}.z'
        assert sha(f)==ref['layers'][str(v)]
        act[j]=np.frombuffer(zlib.decompress(f.read_bytes()),'u1')
    return k,tick,act
def choose(ticks,scheme):
    def sample(h):
        if scheme==1:return len(ticks)-1
        if scheme==2:return min(range(len(ticks)),key=lambda j:abs(h-ticks[j]))
        if scheme==3:return min(range(len(ticks)),key=lambda j:abs(h+5-ticks[j]))
        if scheme==4:return min(range(len(ticks)),key=lambda j:abs(h+13-ticks[j]))
        if scheme==5:return min(range(len(ticks)),key=lambda j:abs(h-3-ticks[j]))
        return next((j for j,t in enumerate(ticks)if t>=h),len(ticks)-1)
    return np.array([sample(t)for t in range(401)],'i')
def samples(m,pools,groups=(),mask=None):
    rows=[];scores=[];index=[];actors={};g=[];uniforms=[]
    for st in pools:
        d=sources(st,'islet',m)
        if not d:continue
        for f in sorted(d.glob(f'{m}-*.npz')):
            stat=read(f.with_suffix('.json'));name=stat['name'];style=stat['group']
            if style in ('rule','bc') or name.startswith(('live64','live65','live66','live67','live70')):continue
            label=st if st!='chalk'else style
            if groups and label not in groups:continue
            if name in actors:continue
            location=file(m,name)
            assert sha(location)==stat['cfg']['peer']
            actors[name]=location
            with np.load(f)as z:batch=z['tr']
            for i,x in enumerate(batch):
                for j,a in enumerate(x):
                    change=(a[:,18]==0)&(np.isin(a[:,19],mask or [17,31])if mask!=[]else (a[:,18]==0))
                    t=np.flatnonzero(change)
                    if not len(t):continue
                    first=int(t[0])
                    score=stat['orders'][i][j]
                    assert score==a[:,10].sum()
                    uniforms.append(np.random.default_rng(stat['seeds'][j]+2-i).random(400))
                    index.append([i,len(actors)-1,first])
                    scores.append(score);rows.append(a);g.append(label)
    assert rows
    return actors,np.array(index,'i2'),np.array(uniforms,'f'),np.array(rows,'i2'),np.array(scores,'i'),np.array(g)
class Task:
    def __init__(self,m,data):
        self.actors,self.meta,self.uniforms,self.rows,self.base,self.g=data
        self.m=m
        dll=self.dll=c.CDLL(str(P/'wharfrun30.dll'))
        I=c.c_int;U=c.c_void_p
        for key,args,ret in [('prepare24',[I,I,I,U,U,I],I),('setup25',[],None),('bank24',[I,U],None),
                 ('play30',[I,U,U,U,U,U,I,I,U,I,U,U,I,U,I,I,U],I)]:
            fn=getattr(dll,key);fn.argtypes=args;fn.restype=ret
        f=tr.file
        tr.file=lambda m,n:self.actors[n]
        self.starts=tr.setup(dll,m,self.actors)
        tr.file=f
    def run(self,k,actions,layers,start,track=False):
        n=len(self.meta);results=np.zeros((n,6),'i2')
        visits=np.full((n,400),-1,'i')if track else None
        si,qi=np.array(k['si'],'i'),np.array(k['qi'],'i')
        boxes=np.array(k.get('boxes',[]),'i')
        active=sum(1<<i for i in k.get('active',[0]if k['nt']==23 else [0,1]))
        status=self.dll.play30(n,self.meta.ctypes.data,self.uniforms.ctypes.data,self.rows.ctypes.data,si.ctypes.data,qi.ctypes.data,
                   k['nv'],k['nt'],actions.ctypes.data,k['states'],layers.ctypes.data,results.ctypes.data,start,visits.ctypes.data if track else None,active,len(boxes),boxes.ctypes.data)
        assert 0<=status<max(10,n//15),(status,n)
        return results,visits
def trial(a,m):
    budget(a.guard)
    data=samples(m,a.pool,a.groups,[])
    filter_side=(data[3][:,0,0]//4%5>2)==a.side
    data=(data[0],*(np.ascontiguousarray(v[filter_side])for v in data[1:]))
    env=Task(m,data);g=env.g;base=env.base
    labels=sorted(set(g))
    print('case',m,len(base),{str(x):(int((g==x).sum()),round(float(np.mean(base[g==x])),2))for x in labels})
    for tag in a.tags:
        budget(a.guard)
        k,ticks,act=load(ROOT/(tag+str(m)+'s'+str(a.side)),m)
        for scheme in a.scheme:
            layers=choose(ticks,scheme)
            for start in a.start:
                out,visits=env.run(k,act,layers,start)
                values=out[:,0];diff=values-base
                print(tag,m,scheme,start,int(diff.sum()),'zero',int((values==0).sum()-(base==0).sum()),'%.2f'%values.mean(),
                    'jams %d gap %d shelf %d weak %d'%tuple(out[:,1:5].mean(0)),
                    *(str(x)+'%+d'%diff[g==x].sum()for x in labels),flush=True)
        del act
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tags',nargs='+');ap.add_argument('--maps',type=int,nargs='+',required=True)
    ap.add_argument('--scheme',type=int,nargs='+',default=[0,1,2])
    ap.add_argument('--start',type=int,nargs='+',default=[-1])
    ap.add_argument('--pool',nargs='+',default=['chalk','stove','rust']);ap.add_argument('--groups',nargs='+')
    ap.add_argument('--guard',type=int,default=2920);ap.add_argument('--all',action='store_true')
    ap.add_argument('--sides',nargs='+',type=int,default=[0,1]);a=ap.parse_args()
    for m in a.maps:
        for a.side in a.sides:trial(a,m)
