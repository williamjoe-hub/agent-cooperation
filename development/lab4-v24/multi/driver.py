"""Reference controller for offline-derived value policies."""
from dynamics import encode
from detect20 import compass
from functools import lru_cache
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
@lru_cache(10)
def load(name):
 a=np.fromfile(D/(name+'.data'),'u8,u4,u4')
 return np.ascontiguousarray(a['f0']), a['f1'].astype('u1')
@lru_cache(12)
def lib(k):
 allf=compass(k)
 default={s:next(t for t in k.moves[s][:4] if t//4!=s//4)%4+4*(s//4) for s in k.moves}
 attention={s:k.sites for s in ()}
 directions=(-k.w,k.w,1,-1)
 for s in k.moves:
  c=s//4+directions[s%4]
  attention[s]=c
 return allf,default,attention
def key24(k,z,i,pose=False,orientation=1):
 if len(z[5])>3:return
 s,q,h,g=z[i],z[1-i],z[2+i],z[3-i]
 allf,default,attention=lib(k)
 c=attention[s]
 if orientation==0 or c in k.floor:s=allf[s]
 elif c in k.counters:
  useful=c in (12,21,30,39,14,23,41)
  if not ((h==1 and any(t==c for t,v in z[5])) or ((h==3 or g!=1) and useful) or (h==5 and min(z[4])>20)):s=default[s]
 elif not ((h==1 and (c in k.onions or c in k.plates)) or (h==9 and c in k.goals) or (h in (3,5) and c in k.pots)):s=default[s]
 if pose:q=allf[q]
 x=0
 for t,v in reversed(z[5]):
  if v==9:return
  x=256*x+t+128*(v==5)
 return (x<<34)|(s<<25)|(q<<16)|((h>>1)<<13)|((g>>1)<<10)|(z[4][0]<<5)|z[4][1]
def lookup(book,key):
 if key is None:return
 labels,moves=book
 j=labels.searchsorted(np.uint64(key))
 if j<len(labels)and labels[j]==key:return int(moves[j])
def choose(e,obs,old):
 m=type(e).mode
 z=encode(e.k,obs)
 if getattr(e,'previous24',None)!=z[2:]:e.previous24=z[2:];e.trail24={}
 n=e.trail24.get(z,0);e.trail24[z]=n+1
 name,pose,ori={1:('near',0,1),2:('pose',1,1),3:('direct',0,1),4:('mixed',0,1),5:('pg',0,1),6:('rules',1,1),7:('all',0,1)}[m%10]
 key=key24(e.k,z,e.role,pose,ori)
 u=lookup(load(name),key)
 e.tag24=(u if u is not None else -1,n)
 if u is None or n>=3:return old(e,obs)
 e.response.reset_motion();e.exchange.clear()
 return u

