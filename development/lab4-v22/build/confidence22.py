"""Stress the single-pot controller against imitation and policy-gradient partners."""
from lab22 import *
import argparse
B=R/'revised'/'src'
sys.path.insert(0,str(B))
from core import kitchen
from dynamics import initial,encode,step,decode
from submission import Agent,Episode
import single22
from belief20 import Belief
native=Episode.act
coef=np.array(read(D/'belief.json')['shared'])
def act(self,obs):
    if self.active or self.single22 is None:return native(self,obs)
    if not Episode.mode:return self.v19act(obs)
    k=self.k;i=self.role;z=encode(k,obs)
    if not hasattr(self,'watch22'):self.watch22=Belief()
    r=self.watch22
    r.update(k,z,i);r.infer(coef)
    def keep():return r.sent(self.v19act(obs))
    if r.stall>=7 or r.repeat>=4 or r.freeze>=24 or r.n<24:return keep()
    if r.clan!=1 or r.error()>.36 or r.error()<.115:return keep()
    if Episode.mode>1 and (r.score[1]-r.score[2]<.48 or r.items<5):return keep()
    u=single22.lookup(self.single22['macro'],single22.state_key(k,z,i,1),obs['remaining'])
    if u is None or r.repeat>=2 and r.last==u and u!=4:return keep()
    r.decisions+=1;self.exchange.clear()
    self.response.reset_motion()
    return r.sent(u)
Episode.act=act
def run(name):
    spec=public()[0]
    k=kitchen(initial(spec,1))
    a=Agent(B);pg=name.startswith('trial')
    out=[]
    if pg:
        sys.path.insert(0,str(P12/'build/drift12'))
        import fixed
        fixed.D=D/'validation'/name
    for m in [0,1,2]:
        Episode.mode=m
        score=[];touch=[]
        for i in [0,1]:
            seeds=[(4663188+int(name[-1])*817 if pg else 355381)+j for j in range(16 if pg else 6)]
            a.reset([s+1+i for s in seeds],i)
            if pg:b=fixed.Fixed('adjusted',0,[s+2-i for s in seeds],1-i)
            else:
                b=panel(name);b.reset([s+2-i for s in seeds],1-i)
            obs=[initial(spec,s)for s in seeds]
            for o in obs[1::2]:o['players'].reverse()
            z=[encode(k,o)for o in obs]
            q=[0]*len(z)
            for t in range(400):
                u,v=a.act_batch(obs),b.act_batch(obs)
                if i:u,v=v,u
                for j,s in enumerate(z):
                    z[j],d=step(k,s,u[j],v[j]);q[j]+=d
                    obs[j]=decode(k,z[j],t+1)
            score.extend(q);touch.extend(getattr(getattr(x,'watch22',None),'decisions',0)for x in a.sessions)
        out.append(dict(score=score,steps=touch))
    print(name,[sum(x['score'])for x in out],[round(np.mean(x['steps']))for x in out],flush=True)
    return out
if __name__=='__main__':
    names=['trial3','trial4','mint','glow','lagoon','quartz','tide','lime']
    with ProcessPoolExecutor(2)as pool:rows=list(pool.map(run,names))
    save(D/'confidence.json',dict(zip(names,rows)))
