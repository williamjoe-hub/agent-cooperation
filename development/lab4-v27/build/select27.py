"""Paired validation for arbitration. Replay the base moves through the selected step, then choose again on schedule."""
import duel27
from regret27 import *
from bench27 import names as population,path,tr,game
def parameters(m,variant):
    gaps=[40,.0,0];p=[0.]*len(TEAMS[m])
    if variant==1:gaps=[27,.022,34]
    if variant==2:gaps=[58,.017,35]
    if variant==3:gaps=[40,.012,0];p[0]=.035
    if variant==4:gaps=[40,.014,0];p[{-1:0,7:2,9:3}.get(m,2)]=.032
    if variant==5:gaps=[72,.032,42]
    if variant==6:gaps=[21,.0,0]
    if variant>=10:gaps=[401,.0,0];p[variant-10]=99.
    return np.array(gaps+p,'f')
class Contest:
    def __init__(self,m,study='chalk',early='base'):
        self.m=m;self.study=study;self.initial=early
        self.dll=dll=lib('bend27'if m==9 else'dash27')
        actors=[];groups=[];indices=[];draw=[];rows=[]
        for category,roster in population(study,m).items():
            if category not in ['mid','ppo','cold','pg','fresh','freshmid','vpg','held']:continue
            for name in roster:
                if not path(early,m,name,study).exists():continue
                a=read(path(early,m,name,study))
                assert sha(duel27.source(m,name))==a['cfg']['peer']
                x=tr(early,m,name,study)
                for i in (0,1):
                    for seed in a['seeds']:
                        draw.append(np.random.default_rng(seed+2-i).random(400))
                        groups.append(category)
                        indices.append([i,len(actors),400])
                assert np.array_equal(game(early,m,name,study),x[:,:,10].sum(1))
                actors.append(name);rows.extend(x)
        if study=='stove':
            import train27
            train27.file=duel27.source
        setup(dll,m,actors)
        self.size=len(rows);self.rows=np.ascontiguousarray(rows,'i2')
        self.orders=self.rows[:,:,10].sum(1)
        self.early=np.where((self.rows[:,:,18]==0).any(1),(self.rows[:,:,18]==0).argmax(1)+1,400)
        self.uniform=np.asarray(draw,'f');self.ids=np.array(indices,'i2')
        self.actors=actors;self.group=np.asarray(groups)
        self.D,flags,bank=experts(m);self.K=len(flags)
        dll.models27.argtypes=[I,U,U];dll.models27.restype=None
        dll.models27(self.K,flags.ctypes.data,bank.ctypes.data)
        self.fn=dll.decision27;self.fn.argtypes=[I]+[U]*8;self.fn.restype=I
    def evaluate(self,net,at,version=0,t=21,n=None,check=False):
        with np.load(ACT/net/f'net{at}.npz')as f:p=joined(f[k]for k in 'AaBbCc')
        assert p.size==(self.D+self.K*31+1)*96+97*48+49*self.K
        args=parameters(self.m,version)
        ids=self.ids.copy();ids[:,2]=np.maximum(self.early,t)
        n=n or self.size;out=np.zeros((n,5),'i2')
        h=np.zeros((n,400,4),'i2')if check else None
        x=np.zeros((n,400,self.D+self.K*32),'f')if check else None
        result=self.fn(n,*[a.ctypes.data if a is not None else None for a in (ids,self.uniform,self.rows,p,args,out,h,x)])
        assert 0<=result<17,result
        return out,h,x
    def run(self,net,at,version,t=21):
        dir=ROOT/'arbitrate'/self.study
        dir.mkdir(exist_ok=True,parents=True)
        f=dir/f'{self.m}_{net}_{at}_{t}_{version}.npz'
        if f.exists():return
        out=self.evaluate(net,at,version,t)[0]
        delta=out[:,0]-self.orders
        nz=int((out[:,0]==0).sum())
        md=' '.join(x+':'+str(int(delta[self.group==x].sum()))for x in sorted(set(self.group)))
        print(self.m,net,at,version,'zero',nz,'gain',int(delta.sum()),md,flush=True)
        np.savez_compressed(f,base=self.orders,stats=out,actors=self.actors,group=self.group,ids=self.ids,began=np.maximum(self.early,t),hash=sha(ACT/net/f'net{at}.npz'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m',type=int);p.add_argument('net');p.add_argument('--at',nargs='+',type=int)
    p.add_argument('--v',nargs='+',type=int,default=[0,1]);p.add_argument('--study',default='chalk')
    p.add_argument('--start',type=int,default=21);p.add_argument('--guard',type=int,default=4250)
    a=p.parse_args();guard(a.guard)
    c=Contest(a.m,a.study)
    print(a.m,'games',c.size,flush=True)
    ep=a.at or sorted(map(int,read(ACT/a.net/'current.json')['checkpoints']))
    for at in ep:
        for v in a.v:c.run(a.net,at,v,a.start)
