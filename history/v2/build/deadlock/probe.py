from arena.engine import Engine
import json,numpy as np
from submission import Agent
from dynamics import *
from core import kitchen
from policy_lib import greedy
from collections import Counter
from pathlib import Path
d=json.load(open('logs/extra.json'));out=Path('build/deadlock')
for row in d['rows']:
 if not 0 in row["orders"]:continue
 i=row['orders'].index(0); role=row['role'];name=row['map'];spec=next(m for m in d['maps'] if m['id']==name)
 ob=Engine(spec).reset(row)[i]
 (out/(name+str(role)+'ob.json')).write_text(json.dumps(ob))
 ag=Agent('src');ag.reset([row['seeds'+str(role)][i]],role)
 rng=np.random.default_rng(row['seeds'+str(1-role)][i])
 k=kitchen(ob);z=encode(k,ob); events=[];score=0
 for t in range(400):
  a=ag.act_batch([ob])[0];b=greedy(ob,1-role,rng,'balanced');pair=(b,a) if role else (a,b)
  events.append((t,tuple((s//4%k.w,s//4//k.w) for s in z[:2]),z[2:4],z[4],z[5],pair,ag.sessions[0].response.idle))
  z,r=step(k,z,*pair);ob=decode(k,z,t+1); score+=r
 print(name,role,i,score,Counter(e[1] for e in events).most_common(4));print(*[events[t] for t in range(400) if not t or events[t][2]!=events[t-1][2] or t in (20,40,60,80,120,180,240,360,399)][:19],sep='\n',flush=True)
 (out/(name+str(role)+'.json')).write_text(json.dumps(events))
