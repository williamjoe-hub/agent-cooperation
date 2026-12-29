from lab9 import *
from pathlib import Path
import inspect,argparse,textwrap
sys.path.insert(0,str(R/'base'))
from submission import Agent
from core import kitchen
from dynamics import initial,encode,decode,step
from responder import Responder
import rolling9
def patch():
    import responder,contract9
    responder.contract9=contract9
    s=inspect.getsource(Responder.policy)
    pos=s.index('        if self.service_model')
    ins="""        if getattr(self,'v9',0):
            choice=(contract9 if self.v9>=20 else rolling9).act(self,z,remaining,self.v9)
            if choice is not None:
                self.bridge.clear()
                ref.prev=None
                ref.plan.clear()
                alt.plan.clear()
                alt.solo.clear()
                self.last=alt.last=choice
                return choice
"""
    responder.rolling9=rolling9
    exec(textwrap.dedent(s[:pos]+ins+s[pos:]),responder.__dict__)
    Responder.policy=responder.policy
def one(job):
    idx,m,cfg=job
    ag=Agent(R/'base')
    o=initial(m,0)
    k=kitchen(o)
    if not rolling9.eligible(k):return dict(idx=idx,rows=[],map=m['id'],family=m['family'])
    rows=[]
    times=time.perf_counter()
    for name in cfg.partners:
        partner=devpeer(name)
        n=cfg.n
        seeds=[cfg.seed+idx*100+j for j in range(n)]
        for mode in cfg.modes:
            scores=[0]*n;hits=[0]*n
            init=time.perf_counter();wall=0;peak=0
            for role in (0,1):
                ids=list(range(role,n,2))
                if not ids:continue
                size=len(ids)
                obs=[initial(m,seeds[j])for j in ids]
                for l,x in enumerate(obs):
                    if l%2:x['players'].reverse()
                states=[encode(k,x)for x in obs]
                ag.reset([seeds[j]+201+role for j in ids],role)
                partner.reset([seeds[j]+202-role for j in ids],1-role)
                for t in range(400):
                    mark=time.perf_counter()
                    a=ag.act_batch(obs)
                    elapsed=time.perf_counter()-mark
                    wall+=elapsed
                    peak=max(peak,elapsed)
                    if not t:
                        for session in ag.sessions:session.response.v9=mode
                    b=partner.act_batch(obs)
                    if role:a,b=b,a
                    for l,j in enumerate(ids):
                        states[l],r=step(k,states[l],a[l],b[l])
                        scores[j]+=r
                        obs[l]=decode(k,states[l],t+1)
                for l,j in enumerate(ids):hits[j]=getattr(ag.sessions[l].response,'visits9',0)
            row=dict(mode=mode,name=name,orders=scores,hits=hits,seeds=seeds,wall=wall,peak=peak,time=time.perf_counter()-init)
            rows.append(row)
    delta={name:[sum(x['orders']) for x in rows if x['name']==name]for name in cfg.partners}
    print(idx,m['id'],delta,round(time.perf_counter()-times,1),flush=True)
    record=dict(idx=idx,map=m['id'],family=m['family'],rows=rows)
    save(D/f'{cfg.title}-{idx}.json',record)
    return record
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('title')
    a.add_argument('--partners',nargs='+',default=['team','neural'])
    a.add_argument('--seed',type=int,default=8321230)
    a.add_argument('--maps',nargs='*',type=int,default=[7,9,4,6,1,5])
    a.add_argument('--gen',nargs='*',type=int,default=[])
    a.add_argument('--types',nargs='+',default=['multiroom','bottleneck','ring','open'])
    a.add_argument('--modes',type=int,nargs='+',default=[0,1])
    a.add_argument('--n',type=int,default=4)
    a.add_argument('--workers',type=int,default=4)
    c=a.parse_args()
    grids=[public()[i] for i in c.maps]+[generate(f,s) for s in c.gen for f in c.types]
    with ProcessPoolExecutor(c.workers,initializer=patch) as pool:
        result=list(pool.map(one,[(i,m,c)for i,m in enumerate(grids)]))
    save(D/(c.title+'.json'),dict(settings=vars(c),results=result,source=sha(D/'rolling9.py'),macro=sha(D/'contract9.py'),base=freeze(R/'base')))
