import os,sys
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent/'build'
sys.path.insert(0,str(B))
import alcove24
from dynamics import encode
from functools import lru_cache
base=alcove24.select
def select(e,r,p,b):
 m=type(e).mode%100
 if m in (1,2):return base(e,r,p,b)
 if r.n<15 or r.stall>=5 or r.repeat>=5 or r.freeze>=24:return
 err=r.error()
 if m<10:
  a,d,c=r.prob
  if err<=.115 or (r.clan==0 and err<.155):return
  if (c-max(a,d)>.5 and r.clan==2 and err>.36) or (err>.45 and r.clan==2):
   if m==8 and r.n>=25:return 'pg'
   return
  if m==3:return 'direct' if d-a>1.5 or err>.34 else 'pose'
  if m==4:return 'direct' if d-a>.1 and err>.23 else 'pose'
  if m==5:return 'direct' if d-a>.1 or err>.305 else 'near'
  if m==6:return 'direct' if err>.23 else 'pose'
  if m==7:return 'pose'
  if m==8:return 'direct' if d-a>.1 or err>.305 else 'pose'
 if m>=10:
  if m==19:return base(e,r,p,b)
  if m==11 and sum(p[3:6])>=.45:return 'direct' if p[5]>.35 else 'pose'
  if m==12 and sum(p[3:6])>=.7:return 'direct' if p[5]>.35 else 'pose'
  if m==13 and sum(p[3:6])>=.7:return 'direct' if p[5]>.4 else 'near' if p[3]>.4 else 'pose'
  if m==14 and sum(p[3:6])>=.87 and err>.12:return 'direct' if p[5]>.45 else 'pose'
  if m==15 and p[6]>.9:return 'pg'
alcove24.select=select
@lru_cache(None)
def tables():
 return alcove24.load(D/(os.environ.get('BOOK','stage')+'.npz'))
@lru_cache(None)
def model():
 import sense24
 return sense24.load(B/'sense24.npz')
def choose(e,obs,old):
 m=type(e).mode%100
 if m<10:return alcove24.choose(e,obs,old,tables())
 import sense24
 if not hasattr(e,'sense24'):e.sense24=sense24.Style(model())
 e.sense24.update(e.k,encode(e.k,obs),e.role)
 u=alcove24.choose(e,obs,old,tables(),e.sense24.prob)
 e.sense24.sent(u)
 return u

