"""A local stress test. Reproduce episodes until a meal stays in hand for at least 10 turns.
Test short responses to encourage delivery, replaying the original as a control.
"""
from spot29 import *
import collections
from core import kitchen
from dynamics import initial,step,encode,decode
from portage29relief import action
from types import SimpleNamespace
def firsthold(x,k):
    hand=0
    for t in range(400):
        if x[t,3]!=9:hand=0
        elif t>0 and x[t-1,3]==9:hand+=1
        if hand==10:return t
    return None
def rehearse(f,modes):
    d=read(f)
    if d['group']!='bc':return []
    case=terrain(d['m']);k=kitchen(initial(case,1));name=d['name']
    tr=np.load(f.with_suffix('.npz'))['tr']
    private=tuple(c for c in k.counters if c%k.w!=k.w//2)
    result=[]
    for i in range(2):
        for j,seed in enumerate(d['seeds']):
            x=tr[i,j]
            if x[0,0]//4%k.w>k.w//2:continue
            cut=firsthold(x,k)
            if cut is None or cut>=385:continue
            budget(3220)
            o=initial(case,seed)
            if j%2:o['players'].reverse()
            z=encode(k,o)
            mate=bob(name,d['m'],[seed+2-i]*len(modes),1-i)
            if not hasattr(mate,'ks'):continue
            mate.ks=[k]*len(modes)
            # Advance independent local generators exactly as the baseline development actor.
            for t in range(cut):
                rng=mate.rng[0]
                if rng.random()<mate.cfg['noise']:rng.integers(5)
                else:rng.random()
                u,v=map(int,x[t,6:8]);z=step(k,z,*((v,u)if i else(u,v)))[0]
            for rng in mate.rng[1:]:rng.bit_generator.state=mate.rng[0].bit_generator.state
            actor=SimpleNamespace(i=i,k=k,side=True,private=private)
            states=[z]*len(modes)
            span=min(400-cut,126);duration=[span]*len(modes);delivered=0
            for dt in range(span):
                t=cut+dt
                actor.hold=(0,10+dt)
                obs=[decode(k,z,t)for z in states]
                partners=mate.act_batch(obs)
                for b,(mode,w,v)in enumerate(zip(modes,states,partners)):
                    if duration[b]<span:continue
                    if not mode:
                        v=int(x[t,7]);u=int(x[t,6])
                    else:
                        u=action(actor,w,t,mode)
                        if u is None:u=int(x[t,6])
                    states[b],reward=step(k,w,*((v,u)if i else(u,v)))
                    if reward:
                        duration[b]=dt+1;delivered+=1
                if delivered==len(modes):break
            duration=np.asarray(duration,int)
            result.append(duration)
            print(f.stem,i,j,cut,*duration,flush=True)
    return result
if __name__=='__main__':
    budget(3220)
    modes=list(range(13))
    for pool,base in (('portage29dev','islet'),('seaside','gale')):
        allrows=[]
        for f in sorted((WORK/'studies'/pool/base).glob('*.json')):
            allrows.extend(rehearse(f,modes))
        if allrows:
            q=np.asarray(allrows,int)
            print(pool,len(allrows),np.sum(q,axis=0),np.sum(q<45,axis=0),flush=True)

