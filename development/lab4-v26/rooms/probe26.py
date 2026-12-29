from train26 import *
def path(tag,m,actor,name):
    return W/'studies'/name/tag/f'{m}-{actor}.json'
def get(tag,m,actor,name):
    return np.load(path(tag,m,actor,name).with_suffix('.npz'))['tr'].reshape(-1,400,24)
def result(tag,m,actor,name):
    return np.array(read(path(tag,m,actor,name))['orders']).reshape(-1)
def getfamilies(m):
    return dict(warm=trainlist[:7],pg=trainlist[7:12],raw=trainlist[12:18],extra=trainlist[18:])
class Roller:
    def __init__(self,m,typ='canto',selection=None,name='dev',tag='base'):
        self.m=m
        self.typ=typ
        self.dll=dll=lib(typ)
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

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('net')
    p.add_argument('--epoch',type=int,nargs='+');p.add_argument('--step',type=int,default=200);p.add_argument('--flag',type=int,nargs='+',default=[1]);p.add_argument('--t',type=int,nargs='+',default=[14,32])
    p.add_argument('--group')
    cfg=p.parse_args();guard(3600)
    epochs=cfg.epoch or sorted(int(p.stem[3:])for p in (ACT/cfg.net).glob('net*.npz')if int(p.stem[3:])%cfg.step==0)
    o=Roller(9,cfg.model,cfg.group)
    z=o.test(cfg.net,epochs[-1],400)
    assert np.array_equal(z[:,0],o.base)
    o.show(z,'base')
    for e in epochs:
        for t in cfg.t:
            for f in cfg.flag:
                z=o.test(cfg.net,e,t,config=f)
                o.show(z,(cfg.net,e,t,f))

