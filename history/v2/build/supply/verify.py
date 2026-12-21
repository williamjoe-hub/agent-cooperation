import sys,variant
sys.modules["cross"]=variant
from submission import Agent
import numpy as np
import dynamics as dy
from core import kitchen
import cross
from policy_lib import greedy
import time,sys,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
maps=json.load(open('public-maps.json'))
def run(job):
 idx,mode,n,style=job
 cross.MODE=mode;cross.cached_search.cache_clear()
 m=maps[idx]
 start=time.time()
 ag=Agent('src')
 scores=[];idle=[];waiting=[]
 for j in range(n):
  seed=30111+j
  role=(j//2)%2
  rng=np.random.default_rng(seed)
  obs=dy.initial(m,seed)
  if j%2:obs["players"].reverse()
  ag.reset([seed],role)
  k=kitchen(obs)
  z=dy.encode(k,obs)
  ourside=z[role] in k.feed
  if False:
   scores.append(-1);idle.append(-1);waiting.append(-1)
   continue
  score=0;wait=0;nwait=0
  for t in range(400):
   a=ag.act_batch([obs])[0];b=greedy(obs,1-role,rng,style)
   z,r=dy.step(k,z,a,b) if not role else dy.step(k,z,b,a)
   obs=dy.decode(k,z,t+1)
   score+=r
   wait+=a==4
   nwait+=sum(x==0 for x in z[4])
  scores.append(score);idle.append(wait);waiting.append(nwait)
 def report(v):
  a=np.array(v).reshape(-1,4)
  return tuple(round(np.mean(a[:,cols]),3) for cols in ((0,3),(1,2),(0,1,2,3)))
 print((idx,mode,style,report(scores),report(idle),report(waiting),round(time.time()-start,2)),flush=True)
 return scores
if __name__=='__main__':
 n=int(sys.argv[1]);modes=list(map(int,sys.argv[2].split(',')));idx=list(map(int,sys.argv[3].split(',')));styles=sys.argv[4].split(',')
 jobs=[(i,mode,n,style) for i in idx for style in styles for mode in modes]
 with ProcessPoolExecutor(2) as pool:
  rows=list(pool.map(run,jobs))
 Path('build/supply/'+sys.argv[5]+'.json').write_text(json.dumps(dict(jobs=jobs,results=rows)))

