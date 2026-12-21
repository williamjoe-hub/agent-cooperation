from submission import Agent
from dynamics import *
from core import kitchen
from policy_lib import greedy
from pathlib import Path
import numpy as np,json
out=Path('build/deadlock')
d=json.load(open('logs/extra.json'))
for row in d['rows']:
 if not 0 in row["orders"]:continue
 i=row['orders'].index(0);role=row['role'];name=row['map']
 ob=json.load(open(out/(name+str(role)+'ob.json')))
 ag=Agent('src');ag.reset([row['seeds'+str(role)][i]],role)
 rng=np.random.default_rng(row['seeds'+str(1-role)][i]);k=kitchen(ob);z=encode(k,ob);score=0
 for t in range(400):
  a=ag.act_batch([ob])[0];b=greedy(ob,1-role,rng,'balanced')
  idle=ag.sessions[0].response.idle;s=z[role]
  if idle>8 and z[2+role]==3 and z[3-role]==1 and max(z[4])>20:
   active=[p for p,timer in zip(k.pots,z[4]) if timer>20 and s in k.dist[p]]
   if active:a=k.first[min(active,key=lambda p:k.dist[p][s])][s]
  pair=(b,a) if role else (a,b);z,r=step(k,z,*pair);ob=decode(k,z,t+1);score+=r
  if r:print(t,end=' ')
 print(name,role,i,score)
