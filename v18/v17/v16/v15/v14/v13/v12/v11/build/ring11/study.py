import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
prior=root/'v10' if (root/'v10').exists() else root.parent/'lab4-v10'
sys.path.insert(0,str(prior/'build'))
from lab10 import *
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path[:0]=[str(D),str(R/'src')]
import argparse
sys.path.insert(0,str(R/'base'))
from core import kitchen
from dynamics import initial,decode,encode,step
from submission import Agent
from responder import Responder
import ring9
import manage11
ref=ring9.recommend
def recommend(self,z,h):
    m=self.style11
    if m==111:
        import selected11
        return selected11.recommend(self,z,h)
    if m in (21,22,23,24):
        if self.unseen:
            return manage11._propose(self,z,h,15+m-21)
        if h<=55 and 12<=len(self.k.floor)<=16:return manage11._propose(self,z,h,15+m-21)
        return ref(self,z,h)
    if m==1 or m==100:
        if m==100 and self.unseen:return manage11._propose(self,z,h)
        if m==100:return ref(self,z,h)
        return manage11._propose(self,z,h)
    if m in (15,16,17,18) and h>55:return ref(self,z,h)
    if m:
        return manage11.recommend(self,z,h,m,ref)
    return ref(self,z,h)
ring9.recommend=recommend

def trial(job):
    idx,name,c=job
    m=public()[idx] if idx<10 else generate('ring',idx)
    k=kitchen(initial(m,0))
    ag=Agent(R/'base');partner=peer(name)

    rows=[]
    start=time.perf_counter()
    for mode in c.modes:
        turns=[];delays=[];scores=[]
        Responder.style11=mode
        for i in (0,1):
            seeds=[c.seed+idx*20+l for l in range(c.n)]
            ag.reset([q+101+i for q in seeds],i)
            partner.reset([q+102-i for q in seeds],1-i)
            obs=[initial(m,s)for s in seeds]
            for x in obs[1::2]:x['players'].reverse()
            z=[encode(k,x) for x in obs]
            counts=[0]*c.n;dt=[0]*c.n;last=[-1]*c.n;aps=[0]*c.n
            for t in range(400):
                a=ag.act_batch(obs);b=partner.act_batch(obs)
                if i:a,b=b,a
                for j in range(c.n):
                    u=z[j]
                    z[j],r=step(k,u,a[j],b[j])
                    if u[i]//4==z[j][i]//4 and u[2+i]==z[j][2+i]:aps[j]+=1
                    if r:
                        dt[j]=max(dt[j],t-last[j]);last[j]=t
                    counts[j]+=r
                    obs[j]=decode(k,z[j],t+1)
            turns.extend(aps);delays.extend([max(399-y,d) for y,d in zip(last,dt)]);scores.extend(counts)
        rows.append(dict(mode=mode,orders=scores,stops=turns,gap=delays))
    v=dict(idx=idx,name=name,rows=rows,seconds=time.perf_counter()-start)
    print(idx,name,[sum(r['orders'])for r in rows],round(v['seconds'],1),flush=True)
    save(D/(c.tag+'-'+str(idx)+'-'+name+'.json'),v)
    return v
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',nargs='+',type=int,default=[4,6])
    p.add_argument('--partners',nargs='+',default=['neural','shared','direct','team','drift','coop'])
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,3,4,6])
    p.add_argument('--n',type=int,default=3)
    p.add_argument('--seed',type=int,default=9073341)
    p.add_argument('--workers',type=int,default=4)
    c=p.parse_args()
    with ProcessPoolExecutor(c.workers) as pool:
        data=list(pool.map(trial,[(i,x,c)for x in c.partners for i in c.maps]))
    save(D/(c.tag+'.json'),dict(config=vars(c),results=data))
