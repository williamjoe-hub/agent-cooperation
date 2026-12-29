"""Basic shelf policy for event-driven measurement."""
from dynamics import encode
from robust import journeys
STOCK=(12,21,30,39)
def batch(e,obs,old,r,mode):
 k=e.k;i=e.role;z=encode(k,obs)
 s,q,h,mate,ts,items=z[i],z[1-i],z[2+i],z[3-i],z[4],dict(z[5])
 p=s//4;b=q//4
 if not hasattr(e,'sticky'):e.sticky=0;e.poslog={};e.block=0;e.lasttime=0
 if getattr(e,'step24',None)!=(h,ts,z[5])or obs['step']>e.lasttime+1:
  e.step24=h,ts,z[5];e.sticky=0;e.poslog={};e.block=0
 e.lasttime=obs['step'];e.sticky+=1
 e.block=1+e.block if b==getattr(e,'q24',None)else 0;e.q24=b
 e.poslog[p]=e.poslog.get(p,0)+1
 alone=mode in (3,4,8)
 if e.sticky>17:return None
 if (h not in (1,3)or min(ts)<=20)and not alone:return None
 route=journeys(k,s,b);full=journeys(k,s,-1)
 def paths(t,side=None):
  for paths in ((full,route)if e.block<1 else(route,full)):
   for m,path in paths.get(t,()):
    if side is None or m//4==side:return path
  return (4,)*50
 def go(t,side=None):
  v=paths(t,side)
  e.tag24=[t,side]
  if e.poslog[p]>=3 and v[0]!=5:
   if e.block>=1 and k.moves[s][v[0]]//4==b:
    candidates=[(e.poslog.get(t//4,0),a) for a,t in enumerate(k.moves[s][:4]) if t//4 not in (p,b)]
    if candidates:return min(candidates)[1]
   if e.sticky%6==5:return (e.sticky+obs["step"]*17)%5
  return v[0]
 if alone:
  if h==9:return go(17)
  if h==5:
   if min(ts)>20:return None
   return go(6 if ts[0]<ts[1] else 32)
  if h==1 and min(ts)<=20:
   if mate!=5 or min(ts)==0 and p%9>=5:return go(k.plates[0])
 need=max(0,ts[1]-20)
 stock=[c for c in STOCK if items.get(c)==3]
 stage=max(0,need-(mate==3 and mode not in (2,4,7))-1)
 if mode in (5,6,7):stage=max(stage,3)
 if mode==8:stage=0
 if h==1:
  if stock and (p%9>=4 or need and len(stock)>=need):
   best=min(stock,key=lambda c:len(paths(c,c+1)))
   return go(best,best+1)
  return go(9)
 if p%9<=2 and len(stock)<stage and (mode!=1 or b%9>=4):
  order=(30,21,12,39)if mode in (6,7)else STOCK
  c=next((c for c in order if c not in items),None)
  if c is not None:return go(c,c-1)
 if need:return go(32)
 if ts[0]>20:return go(6)
 return None
def choose(e,obs,old):
 r=getattr(e,'forecast',None)
 mode=type(e).mode
 if not r or r.n<14:return old(e,obs)
 if mode>10:
  mode-=10
  if r.clan!=2 or r.error()<.36:return old(e,obs)
 if r.error()<=.07 and r.n>35:return old(e,obs)
 a=batch(e,obs,old,r,mode)
 if a is None:return old(e,obs)
 e.response.reset_motion()
 e.exchange.clear()
 return a

