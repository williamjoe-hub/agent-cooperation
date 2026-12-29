"""Read the failure traces of the short ring."""
from lab16 import *
sys.path.insert(0,str(P12/'build/drift12'))
import fixed
from submission import Agent
from dynamics import encode,initial,decode,step
from core import kitchen
from collections import Counter
def observe(g,role,lib,mode):
    name='outside-v16'if g>2 else 'trial-v16' if g else 'v16'
    log=read(D/'validation'/f'{name}.json')
    row=next(x for x in log['rows'if g else 'raw']if x.get('trial',0)==g and x['idx']==1)
    fixed.D=D/'validation'
    if g:fixed.D/=f'trial{g}'
    spec=public()[1]
    keys=[row['seed']+100+j for j in range(24)]
    obs=[initial(spec,key) for key in keys]
    for o in obs[1::2]:o['players'].reverse()
    k=kitchen(obs[0])
    z=[encode(k,o)for o in obs]
    a=Agent(lib)
    a.reset([key+1+role for key in keys],role)
    b=fixed.Fixed(row['peer'],1,[key+2-role for key in keys],1-role)
    trace=[[]for _ in keys]
    count=[0]*24
    if mode>0:
        import ring16
        ring16.enable(mode)
    for t in range(400):
        x,y=a.act_batch(obs),b.act_batch(obs)
        if role:x,y=y,x
        for j,u in enumerate(z):
            v,r=step(k,u,x[j],y[j])
            trace[j].append((u,x[j],y[j],count[j]))
            count[j]+=r
            z[j]=v
            obs[j]=decode(k,v,t+1)
    if not mode:assert count==row['rows'][role]['orders']
    return count,trace
if __name__=='__main__':
    for g in map(int,sys.argv[1:]):
        for i in range(2):
            data,z=observe(g,i,R/'src',0)
            for j,n in enumerate(data):
                if n>6:continue
                runs=Counter(s[0]for s in z[j][-125:])
                print(g,i,j,n,len(runs),runs.most_common(2),flush=True)
                if g==3 and i==0 and j==7:
                    for s in z[j][-14:]:print(s,flush=True)
