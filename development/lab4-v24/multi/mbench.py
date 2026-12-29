"""Map 9 paired rollouts with frozen V22-S and held-out local partner networks."""
from pathlib import Path
import json,sys,os,hashlib,time,argparse,ctypes
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
D=Path(__file__).resolve().parent; R=D.parent; W=R.parent; S=R/'base'
V=W/'lab4-v22'
sys.path.insert(0,str(V/'build'))
from lab22 import public,peer,generate,P12,P21,P20,P19,P18,P17
sys.path[:0]=[str(D),str(S),str(P12/'build/drift12')]
import fixed
# Test-time memory budget only. Shrink memoization caches, never model tables.
import functools
real=functools.lru_cache
def compact(maxsize=128,typed=False):
 return real(maxsize=min(maxsize,4096) if type(maxsize)is int else maxsize,typed=typed)
functools.lru_cache=compact
from submission import Agent,Episode
functools.lru_cache=real
from core import kitchen
from dynamics import initial,encode,step,decode
import numpy as np
assert Path(sys.modules['submission'].__file__).parent==S
BASE=Episode.act
def mem():
 if os.name!='nt':return []
 p=(ctypes.c_size_t*10)()
 ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),ctypes.sizeof(p))
 return [round(p[h]/1048576,1)for h in (1,2,7,8)]
def policy(e,obs):
 if not e.active and Episode.mode:return rule.choose(e,obs,BASE)
 return BASE(e,obs)
Episode.act=policy
def partner(name,seeds,i):
 if name[0].isnumeric():
  v,t=map(int,name.split('_'))
  if v==24:assert t in (1,2)
  fixed.D={24:R,22:V,21:P21,20:P20,19:P19,18:P18,17:P17}[v]/'build/validation'
  if t:fixed.D/='trial'+str(t)
  return fixed.Fixed('adjusted',9,seeds,i)
 b=peer(name);b.reset(seeds,i);return b
def run(a,name,c):
 m=public()[9] if c.map==9 else generate('multiroom',c.map)
 k=kitchen(initial(m,1))
 start=time.perf_counter()
 out=[]
 for mode in c.modes:
  Episode.mode=mode
  tag=f'{c.map}-{name}-{c.seed}-{c.n}-{mode}'
  path=D/f'cache/{tag}.json'
  if mode==0 and path.exists()and not c.trace and not c.repeat:
   out.append(json.loads(path.read_bytes()));continue
  result=[]
  for i in (0,1):
   seeds=[c.seed+j for j in range(c.n)]
   b=partner(name,[s+2-i for s in seeds],1-i)
   a.reset([s+1+i for s in seeds],i)
   obs=[initial(m,s)for s in seeds]
   for o in obs[1::2]:o['players'].reverse()
   z=[encode(k,o)for o in obs];score=[0]*c.n;traj=[[]for _ in z]
   for t in range(400):
    q,r=a.act_batch(obs),b.act_batch(obs)
    if i:q,r=r,q
    for l,u in enumerate(z):
     z[l],p=step(k,u,q[l],r[l]);score[l]+=p
     if c.trace:
      ep=a.sessions[l];rr=getattr(ep,'forecast',None)
      traj[l].append([*u,q[l],r[l],p,getattr(rr,'clan',None), [round(v,1)for v in getattr(rr,'prob',[])],round(rr.error(),2)if rr else -1,getattr(ep,'tag24',None)])
     obs[l]=decode(k,z[l],t+1)
   result+=score
   if c.trace:(D/f'cache/{tag}-{i}.json').write_text(json.dumps(traj))
  out.append(result)
  path.write_text(json.dumps(result))
 print(name,[sum(x)for x in out], [x.count(0)for x in out],round(time.perf_counter()-start,1),mem(),flush=True)
 return out
def main():
 global rule
 p=argparse.ArgumentParser()
 p.add_argument('tag')
 p.add_argument('--trace',action='store_true');p.add_argument('--repeat',action='store_true')
 p.add_argument('--seed',type=int,default=1217616)
 p.add_argument('--map',type=int,default=9)
 p.add_argument('--n',type=int,default=4)
 p.add_argument('--modes',type=int,nargs='+',default=[0])
 p.add_argument('--rule',default='wall')
 p.add_argument('--names',nargs='+',default=['balanced','patient','delivery','mint','tide','glow','luna','mango','indigo','delta','kiwi','bronze','19_0','20_0','21_0','22_0'])
 c=p.parse_args()
 if any(c.modes):rule=__import__(c.rule)
 assert hashlib.sha256((S/'oj.zip').read_bytes()).hexdigest()=='7f1e16c83c18fb7cf8b72f54643f553b903f90d07e4a3e605a6d497b2708f049'
 (D/'cache').mkdir(exist_ok=True)
 print('before',mem(),flush=True)
 # Omit other public layouts from memory in development
 old=np.load
 def load(f,*args,**kwargs):
  a=old(f,*args,**kwargs)
  if Path(f).name=='service22.npz' and c.map==9:a.files=[v for v in a.files if not v.startswith('map') or v=='map9']
  if Path(f).name=='actors19.npz' and c.map==9:a.files=[v for v in a.files if not v.startswith('layout') or v=='layout9']
  return a
 np.load=load
 a=Agent(S);np.load=old
 print('after',mem(),flush=True)
 r={name:run(a,name,c)for name in c.names}
 x=np.concatenate(list(r.values()),axis=1);d=x-x[0]
 print('total',x.sum(1),(x==0).sum(1),'gain',d.sum(1),'win',(d>0).sum(1),'loss',(d<0).sum(1),flush=True)
 (D/f'{c.tag}.json').write_text(json.dumps(dict(opts=vars(c),data=r)))
if __name__=='__main__':main()

