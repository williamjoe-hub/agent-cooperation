from check30 import *
from collections import Counter,deque
from functools import lru_cache
k,board=spec(7)
@lru_cache(None)
def walk(s,t):
    return distance(k,t)[s]
def trace(pos,cmd,verbose=False):
    z=(*pos,1,1,(23,23),())
    prev=[(p,0)for p in pos]; costs=[Counter(),Counter()];ids=[];trips=[[],[]];hold=[];q=0
    for t,c in enumerate(cmd,1):
        acts=divmod(ord(c)-48,6);n,r=step(k,z,*acts);q+=r
        for i,a in enumerate(acts):
            if a!=5:continue
            p,t0=prev[i];s=z[i]
            dt=walk(p,s)+1
            f=s//4+(-k.w,k.w,1,-1)[s%4]
            kind=PUBLIC[7]['grid'][f//k.w][f%k.w]
            event=kind+(f'{f%k.w}{f//k.w}'if kind in 'PW'else '')+{1:'.',3:'o',5:'p',9:'s'}[n[i+2]]
            if t>t0+dt:
                ids.append((i,t0,t,t-t0-dt,event))
            costs[i][event]+=dt
            trips[i].append((t,event,t-t0-dt))
            prev[i]=(s,t)
        z=n
    for j,(p,t)in enumerate(prev):
        if t<len(cmd):ids.append((j,t,len(cmd),len(cmd)-t,'tail'))
    assert q==15
    if verbose:
        print('starts',pos,'due',len(cmd),'work',list(map(lambda a:sum(a.values()),costs)),'delay',ids)
        for j,r in enumerate(trips):print(' '.join(str(t)+e+(f'+{d}'if d else '')for t,e,d in r[-25:]))
    return sum(d for j,t0,t,d,e in ids),ids
if __name__=='__main__':
 p=next(HERE.glob('m7_43ps-44s-45op-20o_2_9*4122261*.json'))
 best={}
 for poses,cmd,d in readrows(p):
    idle,delay=trace(poses[0],cmd)
    if d not in best or idle<best[d][0]:best[d]=(idle,poses[0],cmd)
 for d,t in sorted(best.items())[:2]:trace(*t[1:],True)
