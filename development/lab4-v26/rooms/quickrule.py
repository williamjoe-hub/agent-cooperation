from b26 import *
from cross import intend
class Rule:
    def __init__(self,n,m,seeds,i):
        self.seeds=seeds;self.i=i
        self.style=RULES.index(n)
        self.r=[np.random.default_rng(s)for s in seeds]
        self.k=kitchen(initial(public()[m],seeds[0]))
    def act_batch(self,obs):
        m=self.style;i=self.i;k=self.k
        eps=(.05,.035,.025)[m]
        def one(o,r):
            if r.random()<eps:return int(r.integers(0,5))
            z=encode(k,o)
            a=intend(k,z[i],z[i+2],z[3-i],z[4],z[5],m)
            if a<0:return int(r.integers(0,5)) if r.random()<.15 else 4
            if a<4 and k.moves[z[i]][a]//4==z[1-i]//4:return int(r.integers(0,5)) if r.random()<(.1 if m==2 else .25)else 4
            return int(a)
        return [one(o,r)for o,r in zip(obs,self.r)]
if __name__=='__main__':
    from probe26 import get,path
    k=kitchen(initial(public()[9],110))
    for peer in RULES:
        hist=get('base',9,peer,'dev')
        seeds=read(path('base',9,peer,'dev'))['seeds']
        n=len(seeds);err=0
        for i in (0,1):
            obs=[initial(public()[9],seed)for seed in seeds]
            for o in obs[1::2]:o['players'].reverse()
            actor=Rule(peer,9,[s+2-i for s in seeds],1-i)
            for t in range(400):
                a=actor.act_batch(obs)
                row=hist[i*n:i*n+n,t]
                err+=(row[:,7]!=a).sum()
                for j,(u,v)in enumerate(row[:,6:8]):
                    z=encode(k,obs[j])
                    y,_=step(k,z,*((v,u)if i else(u,v)))
                    obs[j]=decode(k,y,t+1)
        print(peer,err,n*800)

