"""Test reactions to a moving partner on compact kitchens."""
from lab9 import *
from core import kitchen
from dynamics import initial,decode,encode,step
from submission import Agent
from responder import Responder
from robust import plan,COORDINATED,STATIC
import argparse
original=Responder.policy
def wrapped(self,z,rem):
    a=original(self,z,rem)
    g=self.generic
    mode=self.further
    if not mode or g.n<12 or min(self.scores)<.13*self.acc or g.wait>19:return a
    if mode in (1,12,13,14,15):
        if mode==12 and z[4][0]>20:return a
        if mode==13 and z[4][0]<=20:return a
        if mode==14 and (g.error>.32 or z[4][0]>20):return a
        if mode==15 and g.error>.34:return a
        b=g.ctrl.act(decode(self.k,z,400-rem),self.i)
        if b!=a:
            self.last=g.last=b
            self.bridge.clear();g.plan.clear();g.solo.clear()
            self.reference.prev=None;self.reference.plan.clear()
        return b
    if mode==2 and g.mode in (6,7):return a
    if mode>=20 and self.k.ring:return a
    if mode==2:m=g.mode
    elif mode==3:m=2
    elif mode==4:m=0
    elif mode==5:m=8+g.option
    elif mode==6:m=3
    elif mode==7:m=6
    elif mode==8:m=1
    elif mode==9:m=4
    elif mode==10:m=5
    elif mode==11:m=8+2
    if not hasattr(self,'nexts'):self.nexts=[]
    i=self.i
    q=self.nexts
    if q and (q[-1][0][i]!=z[i] or q[-1][0][2:]!=z[2:] or
            self.k.moves[z[i]][q[-1][1]]//4==z[1-i]//4):q.clear()
    if not q:q+=reversed(plan(self.k,i,z,m,min(68,rem),67,6,True))
    if q:
        self.last=g.last=q.pop()[1]
        if self.last!=a:
            self.reference.plan.clear();self.bridge.clear()
            g.plan.clear();g.solo.clear()
        return self.last
    return a
def test(job):
    idx,name,c=job
    m=public()[idx]
    k=kitchen(initial(m,0))
    ag=Agent(R/'src')
    ptr=peer(name)
    Responder.policy=wrapped
    res=[]
    for mode in c.modes:
        allreturns=[]
        for i in (0,1):
            seeds=[c.seed+idx*300+t for t in range(c.n)]
            obs=[initial(m,v) for v in seeds]
            for o in obs[1::2]:o['players'].reverse()
            states=[encode(k,x) for x in obs]
            ag.reset([s+113+i for s in seeds],i)
            ptr.reset([s+114-i for s in seeds],1-i)
            values=[0]*len(obs)
            Responder.further=mode
            for t in range(400):
                a=ag.act_batch(obs);b=ptr.act_batch(obs)
                if i:a,b=b,a
                for j in range(c.n):
                    states[j],r=step(k,states[j],a[j],b[j]);values[j]+=r
                    obs[j]=decode(k,states[j],t+1)
            allreturns+=values
        res.append(dict(mode=mode,orders=allreturns))
    print(idx,name,[sum(r['orders']) for r in res],flush=True)
    return dict(idx=idx,partner=name,rows=res)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',nargs='+',type=int,default=[3,0,1])
    p.add_argument('--names',nargs='+',default=['neural','team','shared','direct'])
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,2,3,4,5,6,7])
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--seed',type=int,default=7240131)
    p.add_argument('--workers',type=int,default=5)
    c=p.parse_args()
    with ProcessPoolExecutor(c.workers) as pool:
        rows=list(pool.map(test,[(idx,n,c)for idx in c.maps for n in c.names]))
    save(D/(c.tag+'.json'),dict(config=vars(c),results=rows))
