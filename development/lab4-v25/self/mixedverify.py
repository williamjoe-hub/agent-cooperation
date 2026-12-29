"""Replay every local greedy exposure with the real V24-R fallback.

The rest of the policy consults Team only through its predicted pair. Both
joint traces are already recorded for these starts. Substituting them here
avoids rebuilding the same stationary graphs for every greedy perturbation.
"""
from controls25 import *
from cold25 import session,submission,inputs

def replay(template,j,v,role,name,seed,trace):
    class Recorded:
        def __init__(self,opt):pass
        def pair(self,obs):return divmod(int(trace[obs['step'],v]),6)
    submission.Team=Recorded
    spec,ss,episodes=inputs(j)
    obs=episodes[v];k=kitchen(obs);z=encode(k,obs)
    ctrl=session(template,[ss[v]],role)
    rng=Clean()if seed is None else np.random.default_rng(seed)
    score=0;path=[];active=400
    for t in range(400):
        x=int(ctrl.act_batch([obs])[0])
        if not ctrl.sessions[0].active:active=min(t,active)
        y=greedy(obs,1-role,rng,name)
        pair=(x,y)if not role else (y,x)
        path.append(pair)
        z,n=step(k,z,*pair)
        score+=n
        obs=decode(k,z,t+1)
    return score,active,path

if __name__=='__main__':
    label=sys.argv[1]
    data=json.loads((WORK/(label+'_mixed.json')).read_text())
    template=submission.Agent(BASE)
    details=[]
    for j,v,role,name,seed,first,when in data:
        if when!=999:continue
        clear();power()
        k,row,spec,A,B=development(j)
        with np.load(WORK/label/f'{j}.npz')as f:new=f['a'].copy()
        oldscore,a,left=replay(template,j,v,role,name,seed,A)
        newscore,b,right=replay(template,j,v,role,name,seed,new)
        change=next((i for i,(x,y)in enumerate(zip(left,right))if x!=y),400)
        print('mixed',j,v,role,name,seed,'active',a,b,'score',oldscore,newscore,'first',change,flush=True)
        details.append(dict(j=j,v=v,role=role,style=name,seed=seed,prior=oldscore,new=newscore,first=change))
    (WORK/(label+'_observed.json')).write_text(json.dumps(details,indent=1))

