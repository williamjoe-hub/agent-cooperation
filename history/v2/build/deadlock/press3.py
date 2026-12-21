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
 drop=None
 for t in range(400):
  a=ag.act_batch([ob])[0];b=greedy(ob,1-role,rng,'balanced')
  idle=ag.sessions[0].response.idle;s=z[role]
  if idle>8 and z[2+role]==3 and z[3-role]==1 and max(z[4])>20:
   active=[p for p,timer in zip(k.pots,z[4]) if timer>20 and s in k.dist[p]]
   if active:a=k.first[min(active,key=lambda p:k.dist[p][s])][s]
   slots=[c for c in k.counters if not c in dict(z[5]) and k.dist[c].get(s,100)<3 and k.dist[c].get(z[1-role],100)<min(k.dist[o][z[1-role]] for o in k.onions)+2 and min(k.dist[o][s] for o in k.onions)>2]
   if slots and min(k.dist[o][s] for o in k.onions)==3:
    c=min(slots,key=lambda c:k.dist[c][z[1-role]]);a=k.first[c][s]
    if a==5:
     drop=c
     print('drop at',t,c)
  if drop and z[2+role]==1 and dict(z[5]).get(drop)==3:
   a=k.first[min(k.onions,key=lambda p:k.dist[p][s])][s]
   if a==5:a=4
  pair=(b,a) if role else (a,b);z,r=step(k,z,*pair);ob=decode(k,z,t+1);score+=r
  if r:print(t,end=' ')
 print(name,role,i,score)

