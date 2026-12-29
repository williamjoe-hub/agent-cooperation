from likely import *
from testfinish import read
def select(e,r,mode):
 t=e.guess24;n=t.n
 if n<(4 if mode in (2,3,4,8) else 6): return
 a,b,d=t.cum[3:];x=max(a,b,d);rule=max(t.cum[:3])
 if x-rule<(3 if mode in (1,5) else 1.7 if mode in (2,8) else 0.5):return
 pg=e.sense24.prob[6]
 if pg>.84 and r.n>21:return
 if (x/n<-1.25 or r.error()>.47) and n>15:return
 if r.clan==2 and r.prob[2]>max(r.prob[:2])+1.5 and r.error()>.33:return
 if d>max(a,b)-(1.5 if mode==4 else 0):return 'direct2'
 return 'nav'
@lru_cache(None)
def model():
 import sense24
 return sense24.load(D.parent/'build'/'sense24.npz')
def choose(e,o,old):
 import sense24
 k=e.k;i=e.role;z=encode(k,o);books=e.config22[1]
 if not hasattr(e,'aware24'):
  e.aware24=Belief();e.guess24=Est();e.sense24=sense24.Style(model())
 r=e.aware24
 e.sense24.update(k,z,i)
 predictor,coef=books['evidence']
 evidence(r,k,r.old,z,i,predictor)
 mode=type(e).mode
 if mode<5 or r.n<40 or (r.n<160 and r.n%3==0):
  e.guess24.obs(k,r.old,z,i,r.last,o['step'])
 r.update(k,z,i);r.infer(coef)
 name=select(e,r,mode)
 e.tag24=(name,[round(x,1)for x in e.guess24.cum],[round(x,2)for x in e.sense24.prob])
 if name is not None and r.stall<5 and r.repeat<5 and r.freeze<24:
  a=None
  key=mod.key(k,z,i,name=='nav')
  if key is not None and o['remaining']<=86 and key<1<<57:
   a=mod.lookup(read(name+'.end'),key|o['remaining']<<57)
  if a is None:a=mod.lookup(read(name+'.data'),key)
  if a is not None and not (a==r.last and a!=4 and r.repeat>=3):
   e.response.reset_motion();e.exchange.clear()
   return e.sense24.sent(r.sent(a))
 return e.sense24.sent(r.sent(old(e,o)))
