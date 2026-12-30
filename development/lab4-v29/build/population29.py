"""Locally trained proxy teams. Teacher weights and OJ seeds are never used."""
from common29 import *
from relaymates import demo,imitate,terrain,rl,gym24
# 131..134 are for training. 151,152 are independent stress tests.
PROFILE={
 131:(25,16,64,.991,.44,.012,.017,.00153,.25,768),
 132:(2,16,48,.995,.83,.018,.024,.00186,.74,704),
 133:(9,16,80,.993,.65,.010,.014,.00133,.55,960),
 134:(0,14,64,.989,.61,.022,.021,.00185,.83,1024),
 151:(14,20,72,.994,.70,.013,.018,.00154,.45,832),
 152:(5,18,64,.988,.36,.009,.016,.00163,.66,896)}
class Specialist(rl.Trainer):
    def rewards(self,epoch):
        c=self.cfg
        # Vary role-specific progress bonuses across environments.
        decay=max(.08,1-epoch/(c['steps']*.91))
        e=self.event
        team=e[:,:,5].reshape(self.horizon,-1,2).sum(2).repeat(2,axis=1)
        gain=e@np.array([.002,.001,.135,.045,.22,0.,0.,-.006,-.002,-.001,-.0008,0.,0.,-.011],'f')
        j=np.arange(self.b)
        role=np.where(j%4<2,(1-2*(j%2))*c["role"],0.)
        gain+= .145*role*(e[:,:,2].astype('f')-e[:,:,4].astype('f'))
        joint=gain.reshape(self.horizon,-1,2).sum(2).repeat(2,axis=1)
        m=c['individual']
        return team+(gain*m+joint*(1-m)+c['shape']*(c['gamma']*self.phi[1:]-self.phi[:-1]))*decay

def work(m,k):
    pre,n,width,gamma,credit,shape,entropy,lr,role,steps=PROFILE[k]
    cfg=dict(map=m,replicate=k,seed=54011912+k*47509+m*39119,n=n,width=width,steps=steps,epochs=3,gamma=gamma,
             shape=shape,individual=credit,entropy=entropy,fill=.135,serve=.22,lr=lr,mb=1152,pretrain=pre,role=role)
    cfg['lambda']=.954
    where=BUILD/('validation' if k>=150 else 'training')/f'peer_{m}_{k}'
    spec=terrain(m)
    sig=memo([Path(__file__),D26/'relaymates.py',*[D26/'coach'/n for n in ('gym24.py','ppo24.py','gym24.cpp','coach24.cpp')]])
    if (where/'done.json').is_file():
        info=read(where/'done.json');assert info['config']==cfg and info['code']==sig
        return
    budget(3120)
    start=time.perf_counter()
    fn=gym24.features
    gym24.features=lambda grid:[j for j in fn(grid) if j%26!=11]
    g=rl.gym(spec,n);gym24.features=fn
    where.mkdir(exist_ok=True,parents=True)
    tr=Specialist(g,cfg);acc=[];demos=[]
    if pre:
        x,y,demos=demo(g,k,cfg['seed'],n)
        acc=imitate(tr,x,y,pre);del x,y
    history=[];checkpoints={}
    for t in range(1,steps+1):
        if t%20==0:budget()
        tr.batch(t-1);history.append(tr.update(t-1))
        if t in (48,112,208,384,576,800,steps):
            pt=where/f'net{t}.npz';tr.output(pt);checkpoints[t]=sha(pt)
            desc=dict(config=cfg,spec=spec,code=sig,accuracy=acc,history=history,demonstration=demos,
                seconds=round(time.perf_counter()-start,3),steps=t*400*n,checkpoints=checkpoints)
            save(where/'current.json',desc)
            print(m,k,t,round(np.mean([r['mean']for r in history[-20:]]),3),desc['seconds'],flush=True)
    save(where/'done.json',desc)
if __name__=='__main__':
    for arg in sys.argv[1:]:work(*map(int,arg.split(':')))

