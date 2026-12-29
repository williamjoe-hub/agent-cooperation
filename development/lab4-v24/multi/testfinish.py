from pathlib import Path
from functools import lru_cache
import numpy as np
import alcove24 as mod
from dynamics import encode
from belief20 import Belief
from detect20 import evidence
D=Path(__file__).resolve().parent
@lru_cache(16)
def read(name):
 x=np.fromfile(D/name,'u8,u4,u4')
 return np.ascontiguousarray(x['f0']),x['f1'].astype('u1')
def choose(e,o,old):
 k=e.k;i=e.role;z=encode(k,o)
 m=type(e).mode
 if not hasattr(e,'esc24'):e.esc24=Belief()
 r=e.esc24
 predictor,coef=e.config22[1]['evidence']
 evidence(r,k,r.old,z,i,predictor)
 r.update(k,z,i);r.infer(coef)
 def keep():return r.sent(old(e,o))
 name={1:'regular',2:'fast',3:'nav',4:'direct2',5:'direct3',6:'updated',7:'exact',8:'fast2'}[m%10]
 if m>=30 and r.n<20:return keep()
 if m>=20 and m<30 and o['remaining']>74:return keep()
 if r.freeze>25 or r.stall>6:return keep()
 key=mod.key(k,z,i,name in ('nav','updated'))
 if key is None:return keep()
 a=None
 if o['remaining']<=95 and m>=10 and key<1<<57:
  a=mod.lookup(read(name+'.end'),key|o['remaining']<<57)
 if a is None:a=mod.lookup(read(name+'.data'),key)
 if a is None or (r.repeat>3 and r.last==a and a!=4):return keep()
 e.response.reset_motion()
 e.exchange.clear()
 return r.sent(a)




