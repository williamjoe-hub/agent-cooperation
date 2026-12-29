"""Paired compact development trials on the original pool."""
from lab8 import *
sys.path.insert(0,str(R/'base'))
from submission import Agent
from responder import Responder,encode_key
from core import kitchen,choose
from dynamics import initial,decode,step,encode
import collab8
import argparse,inspect
def inject():
    import responder,tactic8
    responder.tactic8=tactic8
    src=inspect.getsource(Responder.policy)
    import textwrap
    ins="""if getattr(self, 'coop', None) is not None:
            action8 = collab8.proposal(self, z, remaining, encode_key) if self.coop[2] < 10 else tactic8.tactic(self,z,remaining,self.coop[2])
            if action8 is not None:
                self.bridge.clear()
                ref.prev = None
                ref.plan.clear()
                alt.plan.clear()
                alt.solo.clear()
                self.last = alt.last = action8
                self.accept8 = getattr(self,'accept8',0)+1
                return action8
        """
    responder.collab8=collab8
    src=src.replace('assign(self, z)',ins+'assign(self, z)')
    exec(textwrap.dedent(src),responder.__dict__)
    Responder.policy=responder.policy
def worker(arg):
    idx,modes,partners,n,offset,profile=arg
    m=public()[idx] if idx<10 else generate('bottleneck',88600+idx)
    k=kitchen(initial(m,3))
    p=choose(k.vector,dict(np.load(R/'base/model.npz'))) if profile==-1 else profile
    f=D/f'{idx}-{p}.npz'
    if any(len(k.dist[g])!=len(k.moves) for g in k.pots+k.onions+k.goals+k.plates+k.counters) or k.bridge:
        return dict(idx=idx,skip=True)
    if min((i for i in modes if i),default=10)>=10:table=None
    else:
        with np.load(f) as a:table=tuple(a[n] for n in ('key','a','q'))
    out=[]
    agent=Agent(R/'base')
    since=time.perf_counter()
    for name in partners:
        for i in (0,1):
            partner=peer(name) if name not in ("balanced","patient","delivery") else None
            seeds=[offset+idx*1000+j for j in range(n)]
            for mode in modes:
                agent.reset([s+101+i for s in seeds],i)
                if partner:partner.reset([s+102-i for s in seeds],1-i)
                else:
                    from policy_lib import greedy
                    rngs=[np.random.default_rng(s+102-i) for s in seeds]
                obs=[initial(m,s) for s in seeds]
                for o in obs[1::2]:o['players'].reverse()
                states=[encode(k,o) for o in obs]
                returns=[0]*n
                start=time.perf_counter()
                for t in range(400):
                    a,b=agent.act_batch(obs),partner.act_batch(obs) if partner else [greedy(o,1-i,rng,name) for o,rng in zip(obs,rngs)]
                    if not t and mode:
                        for sess in agent.sessions:sess.response.coop=(p,table,mode)
                    if i:a,b=b,a
                    for j in range(n):
                        states[j],r=step(k,states[j],a[j],b[j])
                        returns[j]+=r
                        obs[j]=decode(k,states[j],t+1)
                out.append(dict(name=name,role=i,mode=mode,orders=returns,accepted=[getattr(u.response,'accept8',0) for u in agent.sessions],seconds=time.perf_counter()-start))
    delta={}
    for name in partners:
        sums=[sum(sum(r['orders']) for r in out if r['name']==name and r['mode']==mode) for mode in modes]
        delta[name]=[u-sums[0] for u in sums]
    print(idx,p,delta,round(time.perf_counter()-since,1),flush=True)
    return dict(idx=idx,model=sha(f) if table else None,profile=p,n=n,offset=offset,rows=out,delta=delta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--maps',type=int,nargs='+',default=[9,7,6,1,4,5])
    p.add_argument('--partners',nargs='+',default=['team','neural'])
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--modes',type=int,nargs='+',default=[0,2,5])
    p.add_argument('--offset',type=int,default=9388100)
    p.add_argument('--profile',type=int,default=-1)
    q=p.parse_args()
    jobs=[(i,q.modes,q.partners,q.n,q.offset,q.profile) for i in q.maps]
    with ProcessPoolExecutor(q.workers,initializer=inject) as pool:
        data=list(pool.map(worker,jobs))
    save(D/(q.tag+'.json'),dict(config=vars(q),script=sha(D/'collab8.py'),tactic=sha(D/'tactic8.py'),results=data))
