import numpy as np,sys,json
from core import kitchen
from dynamics import initial,encode,step
from pathlib import Path as P
D=P(__file__).resolve().parent
R=D.parents[1]
maps=json.loads((R/'public-maps.json').read_bytes())
def skills(idx):
 m=maps[idx]
 o=initial(m,0)
 k=kitchen(o)
 w=k.w
 data=np.load(R/'base/skills.npz')
 for j in range(len(data.files)//4):
  if data['board'+str(j)].tolist()!=o['objects']:continue
  v=str(j)
  for p,t,mv in zip(data['poses'+v].tolist(),data['orders'+v].tolist(),data['move'+v].tolist()):
   yield k,(*p,1,1,tuple(23 for _ in k.pots),()),[x for x in t if x<999],tuple(divmod(a,6)for a in mv)
def trace(k,z,mv):
 hist=[];times=[]
 for t,(a,b)in enumerate(mv):
  hist.append(z)
  u,r=step(k,z,a,b)
  if r:times.append(t+1)
  z=u
 return hist+[z],times
def show(idx):
 print(idx,maps[idx]['grid'])
 x=list(skills(idx));k,z,times,mv=min(x,key=lambda e:(-len(e[2]),e[2][-1]))
 print(z,times,len(x))
 both=[[],[]]
 states,serv=trace(k,z,mv)
 for n,(u,v)in enumerate(zip(states,states[1:])):
  for i in [0,1]:
   if u[i+2]!=v[i+2]:
    c=u[i]//4+(-k.w,k.w,1,-1)[u[i]%4]
    both[i].append((n+1,c,u[i+2],v[i+2]))
 print(both[0][:24],both[1][:24])
 print([(q,states[q])for q in serv])
if __name__=='__main__':
 for idx in (2,4,6):show(idx)

