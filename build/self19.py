from lab19 import *

from submission import Agent,Episode
from dynamics import initial,encode,decode,step
from core import kitchen
from agents19 import layout
from compose19 import upgrade,realized,eligible
def run(m):
    spec=layout(m);a=Agent(R/'base');Episode.skip=False;Episode.grade=0
    starts=list(range(357281,357287))
    obs=[initial(spec,s)for s in starts]
    a.reset(starts,0);k=kitchen(obs[0]);old=[];new=[]
    if not eligible(k):return
    for t in range(21):
        a.act_batch(obs)
        obs=[decode(k,e.expected,t+1)for e in a.sessions]
    start=time.perf_counter()
    for e in a.sessions:
        p=e.team.actions[21:]
        z=e.expected
        x=upgrade(k,z,379,e.option,p)
        old.append(realized(k,z,p,379,e.option))
        new.append(realized(k,z,x,379,e.option))
    print(m,old,new,sum(new)-sum(old),round(time.perf_counter()-start,3),flush=True)
    return [m,sum(new)-sum(old)]
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:
        print(list(pool.map(run,[a+str(v)for v in range(23309,23318)for a in 'mrbo'][::1])))

