"""Replay matched episode prefixes while changing the policy for their suffix."""
from train27 import *
from bench27 import path,game as result,tr as get,names as population
def getfamilies(name,m):
    return {k:v for k,v in population(name,m).items() if k in ('mid','ppo','pg','cold','hand','vpg','held')}
class Roller:
    def __init__(self,m,typ='canto',selection=None,name='chalk',tag='base'):
        self.m=m
        self.typ=typ
        self.dll=dll=lib('duskfast27' if m==9 else 'latefast27')
        self.fn=dll.parts27
        self.fn.argtypes=[I]+[U]*6+[I];self.fn.restype=I
        school=getfamilies(name,m)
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


    def key(self,t):
        if str(t)=='anchor':
            yes=self.tr[:,:,19]==14
            return np.where(yes.any(1),yes.argmax(1),400)
        if str(t)=='first':return self.early
        if str(t).isdigit():return np.maximum(int(t),self.early)
        return np.load(D27/'gates'/f'{t}_{self.m}_{self.study}.npz')['t']
    def run(self,net,at,t,config,study):
        self.study=study
        p=ROOT/'replay'/study/f'{self.m}_{net}_{at}_{t}_{config}.npz'
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            return
        ts=self.key(t)
        stats=self.test(net,at,ts,config)
        assert stats[:,2].sum()<15,stats[:,2].sum()
        gain=stats[:,0]-self.base
        np.savez_compressed(p,base=self.base,stats=stats,group=self.group,actors=self.names,idx=self.ids[:,1],began=ts,roles=self.ids[:,0],sig=self.signature,model=sha(ACT/net/f'net{at}.npz'))
        print(net,at,t,config,'zero',int(sum(stats[:,0]==0)),'gain',gain.sum(), *(g+':'+str(gain[s].sum())for g,s in self.spans.items()),flush=True)

def run():
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('nets',nargs='+')
    p.add_argument('--study',default='chalk');p.add_argument('--selection',default='')
    p.add_argument('--at',type=int,nargs='+',default=[])
    p.add_argument('--times',nargs='+',default=['309'])
    p.add_argument('--cfg',type=int,nargs='+',default=[0]);p.add_argument('--guard',type=int,default=4875)
    a=p.parse_args();guard(a.guard)
    x=Roller(a.m,selection=a.selection,name=a.study)
    print('games',len(x.base),'zero',sum(x.base==0),flush=True)
    for at in (a.at or sorted({int(q.stem[3:])for net in a.nets for q in (ACT/net).glob('net*.npz')if q.stem[3:].isdigit()})):
        for net in a.nets:
            if not (ACT/net/f'net{at}.npz').exists():continue
            for t in a.times:
                for c in a.cfg:x.run(net,at,t,c,a.study)
if __name__=='__main__':run()


