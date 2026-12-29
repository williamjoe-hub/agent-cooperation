from dynamics import encode
from service22 import state_key,lookup
from functools import lru_cache
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
@lru_cache(None)
def fetch(label):
 name=label.split('_')[0]
 f=D.parents[1]/'lab4-v22/build/train'/(label+'.data')
 m=np.fromfile(f,dtype='u8,u4,u4')
 return np.ascontiguousarray(m['f0']),m['f1'].astype('u1')
def choose(e,obs,old):
 z=encode(e.k,obs)
 m=type(e).mode
 if not hasattr(e,'trail'):e.trail={};e.prev24=None
 if z[2:]!=e.prev24:e.trail.clear()
 e.prev24=z[2:]
 n=e.trail.get(z,0);e.trail[z]=n+1
 if n>=3:return old(e,obs)
 for label,kind in {1:[('macro9_1',1)],2:[('motion9_3',3)],3:[('actor9_2',2)],4:[('cool9_0',0)],5:[('bring9_0',0)],6:[('macro9_1',1),('motion9_3',3)]}[m]:
  u=lookup(fetch(label),state_key(e.k,z,e.role,kind),obs['remaining'])
  if u is None:continue
  e.response.reset_motion()
  e.exchange.clear()
  return u
 return old(e,obs)

