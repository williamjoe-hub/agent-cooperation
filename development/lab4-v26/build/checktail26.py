"""Exact-prefix endpoint study. Only unmodified functions or our own local peer models."""
from rollinfo25 import *
from lastcall26 import Closing
import argparse,copy
from policy_lib import greedy,feature_tensor
def state0(z,i,k):
    return (int(z[i]),int(z[1-i]),1,1,(23,)*len(k.pots),())
def lift(v,z,k,i):
    return step(k,z,int(v[6+i]),int(v[7-i]))
class Peer:
    def __init__(self,m,name,i,seed):
        self.rule=name if name in RULES else ''
        self.i=i;self.m=m
        self.rng=np.random.default_rng(seed)
        if not self.rule:
            self.b=Local(name,m,[seed],i)
            self.u=self.rng.random(400)
    def step(self,k,z,t):
        obs=decode(k,z,t)
        if self.rule:return greedy(obs,self.i,self.rng,self.rule)
        A,a,B,b,C,c=self.b.p
        x=feature_tensor(obs,self.i).ravel().astype('f')
        if self.b.kind=='raw':x=x[self.b.idx]*self.b.scale
        y=(np.tanh(np.tanh(x@A+a)@B+b)@C+c)[:6]
        p=np.exp(y-y.max()).astype(float);p/=p.sum()
        return int(np.searchsorted(np.cumsum(p),self.u[t],side='right'))
def episode(m,name,i,seed,tr,k,versions,lo=364):
    peer=Peer(m,name,1-i,seed+2-i)
    z=state0(tr[0],i,k)
    history=[];states=[]
    for t,row in enumerate(tr):
        if t>=lo:
            history.append(z)
            if peer.rule:states.append(peer.rng.bit_generator.state)
        if peer.rule or t>=lo:
            b=peer.step(k,z,t)
            assert b==row[7],(m,name,i,t,b,row[7])
        z,_=lift(row,z,k,i)
    total=tr[:,10].sum()
    out=[];memo={}
    for version in versions:
        a=Closing();delta=0;hits=0;cut=400;branch=False
        for t in range(lo,400):
            row=tr[t]
            if not branch:z=history[t-lo]
            action=a.choose(k,z,i,400-t,version)if not row[18] or branch else None
            if action is None:action=int(row[6])
            assert not branch or a.live
            a.move=action
            if action!=row[6] and not branch:
                branch=True;cut=t
                if peer.rule:peer.rng.bit_generator.state=states[t-lo]
            if not branch:continue
            if not peer.rule and (z,t) in memo:b=memo[z,t]
            else:b=peer.step(k,z,t);memo[z,t]=b
            z,r=step(k,z,*((b,action)if i else(action,b)))
            delta+=r-int(row[10]);hits+=1
        out.append((int(total+delta),cut))
    return out
def run(a):
    guard(a.guard)
    folder=D/'last'/a.study/a.tag
    folder.mkdir(exist_ok=True,parents=True)
    tic=time.perf_counter()
    for m in a.maps:
        k=kitchen(initial(public()[m],112))
        sources=sorted((R/'studies'/a.dataset/a.tag).glob(f'{m}-*.json'))
        for f in sources:
            meta=read(f);name=meta['name']
            if name in BC:continue
            group='rule'if name in RULES else'pg'if name.startswith('pg')else'ppo'if name.startswith('live')else'aux'
            if group not in a.groups:continue
            dst=folder/f.name
            if dst.exists():continue
            tr=get(a.tag,m,name,a.dataset)
            seeds=meta['seeds']*2
            if available()<3550:guard(4450)
            vals=[episode(m,name,int(j>=len(tr)//2),seeds[j],log,k,a.v)for j,log in enumerate(tr)]
            scores,cuts=np.array(vals).transpose(2,1,0)
            base=tr[:,:,10].sum(1)
            assert np.all(base==np.array(meta['orders']).ravel())
            out=dict(name=name,m=m,cfg=a.v,group=group,base=base.tolist(),new=scores.tolist(),cut=cuts.tolist(),
                     origin=sha(f),src=sha(D/'lastcall26.py'),script=sha(__file__))
            save(dst,out);print(m,name,(scores-base).sum(1).tolist(),int(time.perf_counter()-tic),flush=True)
def report(study,tag,groups=('ppo','aux','pg','rule'),ms=range(10),detail=False):
    root=D/'last'/study/tag
    details=defaultdict(list);v=None
    for p in root.glob('*.json'):
        u=read(p)
        if u['group']not in groups or u['m']not in ms:continue
        if v is None:v=u['cfg']
        else:assert u['cfg']==v
        x=np.array(u['new'])-u['base']
        for key in [u['m'],u['group'],'sum']:details[key].append(x)
    if not details:return
    print(study,tag,'variants',v)
    for key in list(range(10))+list(groups)+['sum']:
        if key not in details:continue
        x=np.concatenate(details[key],axis=1)
        print(key,x.shape[1],x.sum(1).tolist(),'loss',(x<0).sum(1).tolist()if detail or key=='sum' else '')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study');p.add_argument('tag');p.add_argument('maps',nargs='+',type=int)
    p.add_argument('--v',nargs='+',type=int,default=[251,280,301,302,303,305,321,361])
    p.add_argument('--groups',nargs='+',default=['ppo','pg','aux','rule']);p.add_argument('--dataset',default='probe')
    p.add_argument('--guard',type=int,default=4950);a=p.parse_args();run(a)
