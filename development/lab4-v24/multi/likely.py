from functools import lru_cache
import sys,math,os
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'build'))
from dynamics import encode,step
from detect20 import evidence
from belief20 import Belief
import numpy as np,alcove24 as mod
from sense24 import rule
from partner6 import encode_menu
from neural_partner import feature
@lru_cache(2)
def net():
 from lab22 import peer
 def group(names):
  rows=[peer(n)for n in names]
  return [(b.w if hasattr(b,'w')else b.weights,b.cfg['temperature']if hasattr(b,'cfg') else b.temperature,b.cfg['noise']if hasattr(b,'cfg')else b.noise)for b in rows]
 return group(('birch','clerk','rose')),group(('cedar','pilot','mango')),group(('oak','runner','sous'))
def movement(k,z,j,t,model,options):
 rows=[]
 for n,group in enumerate(model):
  if n<2:f,m=encode_menu(k,z,j,t,'pose' if n==0 else'distance')
  else:f=feature(k,z,j,t);m=range(6)
  x=np.asarray(f,'f')
  choices=[s for s,v in enumerate(m)if v in options]
  excluded=[s for s,v in enumerate(m)if v<0]
  prob=0.
  act_noise=sum(v<5 for v in options)/5.
  for weights,temp,noise in group:
   a,b,c,d,e,h=weights
   v=np.maximum(np.maximum(x@a+b,0)@c+d,0)@e+h
   if n!=2:v[[0,1,2,3,5]]-=2.7;v[excluded]=-90.
   v=np.exp((v-v.max())/temp)
   prob+=noise*act_noise+(1-noise)*float(v[choices].sum()/max(1.e-7,v.sum()))
  rows.append(prob/len(group))
 return rows
class Est:
 def __init__(self):
  self.cum=[0.]*6;self.n=0;self.moves=0
 def obs(self,k,o,z,i,last,t):
  if o is None:return
  j=1-i;s=o[j];h=o[2+j];v=o[2+i];cell=o[i]//4
  if h!=z[2+j]:acts=(5,)
  elif z[j]!=o[j]:acts=(z[j]%4,)
  else:acts=tuple(b for b in range(6) if step(k,o,*((b,last)if i else(last,b)))[0]==z)
  if not acts:return
  n=sum(u<5 for u in acts);pr=[]
  for g in range(3):
   b,p=rule(k,s,h,v,o[4],o[5],cell,g)
   pr.append(.2*p*n+(1-p)*(b in acts))
  pr+=movement(k,o,j,t-1,net(),acts)
  self.cum=[a+math.log(max(.0008,x)) for a,x in zip(self.cum,pr)]
  self.n+=1
 def select(self,e,r,mode):
  n=self.n
  if n<6:return
  a,b,d=self.cum[3:];x=max(a,b,d);rule=max(self.cum[:3])
  t=(x-rule)
  if t<(3 if mode==1 else 6 if mode==2 else 1):return
  if (x/n< -1.25 or r.error()>.47)and n>15:return
  if r.clan==2 and r.prob[2]>max(r.prob[:2])+1.5 and r.error()>.33:return
  if d>max(a,b):return 'direct'
  if b>a and mode in (3,4):return 'near'
  return 'pose'
@lru_cache(2)
def tables():return mod.load(D/(os.environ.get('BOOK','stage')+'.npz'))
def choose(e,o,old):
 k=e.k;i=e.role;z=encode(k,o);books=e.config22[1]
 if not hasattr(e,'aware24'):e.aware24=Belief();e.guess24=Est()
 r=e.aware24
 predictor,coef=books['evidence']
 evidence(r,k,r.old,z,i,predictor)
 e.guess24.obs(k,r.old,z,i,r.last,o['step'])
 r.update(k,z,i);r.infer(coef)
 mode=type(e).mode
 name=e.guess24.select(e,r,mode)
 e.tag24=(name,[round(x,1)for x in e.guess24.cum])
 if name is not None and r.stall<5 and r.repeat<5 and r.freeze<24:
  a=mod.lookup(tables().get(name),mod.key(k,z,i,name=='pose'))
  if a is not None and not (a==r.last and a!=4 and r.repeat>=3):
   e.response.reset_motion();e.exchange.clear()
   return r.sent(a)
 return r.sent(old(e,o))

