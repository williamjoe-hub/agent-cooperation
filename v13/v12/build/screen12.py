"""Paired ablations from identical state and RNG just before the endgame."""
from lab12 import *
import argparse,copy
sys.path.insert(0,str(R/'base'))
from core import kitchen
from dynamics import initial,step,decode,encode
from submission import Agent, Episode
from cross import predict
from robust import intent
def partner(name):
    if name in ['cedar','birch','oak']:
        sys.path.insert(0,str(P11/'build'))
        import lab11
        return lab11.peer(name)
    return panel(name)
def check(job):
    code,name,c=job
    start=time.perf_counter()
    spec=public()[int(code)] if code.isnumeric() else generate(*[code.split('-')[0],int(code.split('-')[1])])
    k=kitchen(initial(spec,0))
    ag=Agent(R/'base');mate=partner(name)
    out=[dict(mode=m,orders=[],seconds=[],ends=[],searches=[])for m in c.modes];history=[]
    def play(ag,mate,i,z,t0,t1,mode):
        n=len(z)
        orders=[0]*n; times=[[]for _ in z]
        wall=0.
        for t in range(t0,t1):
            obs=[decode(k,state,t) for state in z]
            tic=time.perf_counter()
            if mode:
                from sprint12 import choose
                a=[choose(e,o,u,mode,Episode.act)for e,o,u in zip(ag.sessions,obs,z)]
            else:a=ag.act_batch(obs)
            wall+=time.perf_counter()-tic
            b=mate.act_batch(obs)
            if i:a,b=b,a
            for j,u in enumerate(z):
                z[j],r=step(k,u,a[j],b[j])
                orders[j]+=r
                if r:times[j].append(t+1)
        return orders,times,wall
    for i in (0,1):
        seeds=[c.seed+sum(ord(t)for t in code)*357+l for l in range(c.n)]
        ag.reset([u+101+i for u in seeds],i);mate.reset([u+102-i for u in seeds],1-i)
        obs=[initial(spec,u) for u in seeds]
        for x in obs[1::2]:x['players'].reverse()
        z=[encode(k,x) for x in obs]
        pref,prtimes,t=play(ag,mate,i,z,0,400-c.h,0)
        history.extend([dict(role=i,orders=pref[j],finish=prtimes[j],z=z[j],acc=e.response.acc,err=min(e.response.scores),special=e.response.special,mode=e.response.generic.mode)for j,e in enumerate(ag.sessions)])
        for v in out:
            me=copy.copy(ag);me.sessions=copy.deepcopy(ag.sessions,{id(k):k})
            peer=copy.deepcopy(mate,{id(k):k})
            score,ends,wall=play(me,peer,i,z.copy(),400-c.h,400,v['mode'])
            v['orders']+=score;v['seconds'].append(wall);v['ends']+=ends
            v['searches']+=[getattr(e,'searched12',0)for e in me.sessions]
    r=dict(code=code,map=spec['id'],partner=name,history=history,rows=out,seconds=time.perf_counter()-start)
    save(D/(c.tag+'-'+code+'-'+name+'.json'),r)
    print(code,name,[sum(v['orders'])for v in out],round(r['seconds'],2),flush=True)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--maps',nargs='+',default=list('01345679'))
    p.add_argument('--partners',nargs='+',default=['balanced','delivery','patient','team','neural','drift'])
    p.add_argument('--modes',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--n',type=int,default=4);p.add_argument('--seed',type=int,default=517773)
    p.add_argument('--h',type=int,default=55);p.add_argument('--workers',type=int,default=6)
    c=p.parse_args()
    with ProcessPoolExecutor(c.workers)as pool:
        results=list(pool.map(check,[(k,v,c)for v in c.partners for k in c.maps]))
    save(D/(c.tag+'.json'),dict(config=vars(c),results=results))

