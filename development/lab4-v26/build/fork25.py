"""Replay complete prefixes from baseline. Score a new decision from the same information set."""
from drive25 import *
from rollinfo25 import path,get,deck,result
def getfamilies(m):
    if m in (2,8):return dict(
        new='live44-96,live45-192,live46-192,live47-160'.split(','),
        imit='live44-0,live45-0,live46-0,live47-0'.split(','),
        warm='live40-96,live41-96,live42-128,live43-128,live38-128,live39-128,live41-64'.split(','),
        easy='live32-96,live33-96,live34-96,live35-96'.split(','),
        old=deck('style',m)if m==2 else[])
    if m==3:return dict(
        fresh='live44-96,live45-192,live46-192,live47-160'.split(','),
        imit='live44-0,live45-0,live46-0,live47-0'.split(','),
        warm=deck('style',m),more=deck('stress',m),raw=deck('new',m))
    return dict(
        raw=['wide-3-200','scratch-1-96','wide-4-104','scratch-2-64','supply-1-168','serve-1-168'],
        warm=['live0-128','live1-160','live2-128','live2-64'],
        pg=['pg24_11','pg24_13','pg24_17','pg24_21'],
        MorePG=['pg24_12','pg24_14','pg24_15','pg24_16','pg24_18','pg24_19','pg24_20','pg24_22'],
        more=deck('stress',m))
class Roller:
    def __init__(self,m,typ='canto',selection=None,name='probe',tag='base'):
        self.m=m
        self.typ=typ
        self.dll=dll=lib('fork'+typ)
        self.fn=dll.resume25
        self.fn.argtypes=[I]+[U]*6+[I];self.fn.restype=I
        school=getfamilies(m)
        if selection:school={g:school[g]for g in selection.split(',')}
        self.school=school
        self.names=names=[]
        self.ids=ids=[]
        cuts=[0]
        self.spans={}
        self.group=[]
        log=[];draws=[]
        self.signature=[]
        for family,actors in school.items():
            start=cuts[-1]
            for actor in actors:
                if not path(tag,m,actor,name).exists():continue
                j=len(names);names.append(actor)
                p=path(tag,m,actor,name)
                doc=read(p)
                assert doc['cfg']['peer']==sha(file(m,actor))
                self.signature.append([actor,sha(p),sha(p.with_suffix('.npz'))])
                series=get(tag,m,actor,name)
                assert np.array_equal(series[:,:,10].sum(1),result(tag,m,actor,name))
                for i in [0,1]:
                    for seed in doc['seeds']:
                        ids.append([i,j,400])
                        self.group.append(family)
                        draws.append(np.random.default_rng(seed+2-i).random(400,dtype='d'))
                log.extend(series)
                cuts.append(cuts[-1]+len(series))
            if cuts[-1]>start:self.spans[family]=slice(start,cuts[-1])
        self.group=np.asarray(self.group)
        self.ids=np.array(ids,np.int16)
        self.tr=np.ascontiguousarray(log,np.int16)
        self.uniforms=np.asarray(draws,'f')
        self.side=self.tr[:,0,0]//4%len(public()[m]['grid'][0])<len(public()[m]['grid'][0])//2
        self.base=self.tr[:,:,10].sum(axis=1)
        self.early=np.minimum((self.tr[:,:,18]==0).argmax(axis=1)+1,400)
        self.early[self.tr[:,-1,18]==1]=400
        setup(dll,m,names)
    def test(self,net,at,t,config=0,return_path=False):
        ids=self.ids.copy()
        ids[:,2]=np.maximum(self.early,t)
        with np.load(ACT/net/f'net{at}.npz',allow_pickle=False)as d:p=joined(d[h]for h in 'AaBbCc')
        stats=np.zeros((len(ids),6),np.int16)
        full=np.zeros((len(ids),400,4),np.int16)if return_path else None
        ret=self.fn(len(ids),ids.ctypes.data,self.uniforms.ctypes.data,self.tr.ctypes.data,p.ctypes.data,stats.ctypes.data,full.ctypes.data if return_path else None,config)
        assert ret>=0,ret
        return (stats,full)if return_path else stats
    def show(self,stats,key=''):
        scores=stats[:,0]
        gain=scores-self.base
        print(key,int(stats[:,2].sum()),'regress',int((gain<0).sum()),'improve',int((gain>0).sum()),
              'zero',int((scores==0).sum()),'avg',round(float(scores.mean()),3),
              'sides',np.round([gain[self.side].mean(),gain[~self.side].mean()],3),{k:round(float(gain[v].mean()),2)for k,v in self.spans.items()},flush=True)
def execute(a):
    guard(a.guard)
    obj=Roller(a.m,a.method,a.groups)
    print('partners',len(obj.names),'episodes',len(obj.ids),flush=True)
    for tag in a.agents:
        key=a.prefix+'_'+tag
        out=D/'forks'/f'{key}.json'
        root=ACT/tag
        cfg=read(root/'current.json')['config']
        assert cfg['m']==a.m and cfg['method']==a.method+'25'
        data=dict(m=a.m,actors=obj.signature,description=vars(a),net=tag,source=sha(__file__),loader=sha(ACT/'resume25.h'),
            baseline=obj.base.tolist(),family=obj.group.tolist(),side=obj.side.tolist(),peers=obj.ids[:,1].tolist(),rows=[])
        if out.exists():
            prev=read(out);assert all(prev[k]==v for k,v in data.items()if k!='rows'),key
            data=prev
        rem={(r['at'],r['delay'],r['config'])for r in data['rows']}
        when=sorted([int(p.stem[3:])for p in root.glob('net*.npz')])
        epochs=a.epoch if a.epoch else [w for j,w in enumerate(when)if j%a.stride==0 or w==when[-1]]
        ref=obj.test(tag,epochs[-1],400)
        print('replay',len(ref)*400,'differing teammate draws',int(ref[:,2].sum()),flush=True)
        assert np.array_equal(ref[:,0],obj.base)
        assert ref[:,2].sum()<max(4,len(ref)*.1),ref[:,2].sum()
        obj.show(ref,'baseline')
        data['validation']=int(ref[:,2].sum())
        for epoch in epochs:
            for t in a.times:
                for config in a.flags:
                    if (epoch,t,config)in rem:continue
                    if available()<a.guard-1500:guard(a.guard-700)
                    stats=obj.test(tag,epoch,t,config)
                    obj.show(stats,(tag,epoch,t,config))
                    item=dict(at=epoch,delay=t,config=config,score=stats[:,0].tolist(),stuck=stats[:,5].tolist(),sha=sha(root/f'net{epoch}.npz'))
                    data['rows'].append(item)
                    save(out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prefix');p.add_argument('method');p.add_argument('m',type=int);p.add_argument('agents',nargs='+')
    p.add_argument('--times',nargs='+',type=int,default=[14]);p.add_argument('--flags',nargs='+',type=int,default=[0])
    p.add_argument('--stride',default=3,type=int);p.add_argument('--epoch',type=int,nargs='+')
    p.add_argument('--guard',default=3250,type=int);p.add_argument('--groups')
    execute(p.parse_args())
