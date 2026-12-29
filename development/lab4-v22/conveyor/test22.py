"""Paired evaluation of counter cooperation under the V19 interface."""
import multiprocessing as mp
from pathlib import Path
import sys,time,os,json,hashlib
D=Path(__file__).resolve().parent
V19=D.parents[1]/'lab4-v19' if (D.parents[1]/'lab4-v19').is_dir() else D.parent/'base'
V21=D.parents[1]/'lab4-v21-r' if (D.parents[1]/'lab4-v21-r').is_dir() else D.parent/'v21'
sys.path.insert(0,str(V21/'build'))
from lab21 import public,generate,peer,P12
SRC=V19/'src' if (V19/'src').is_dir() else V19
sys.path.insert(0,str(SRC))
from submission import Agent,Episode
from core import kitchen
from dynamics import initial,decode,encode,step
import numpy as np
OLD=Episode.act
DUMP=D/'cache'
DUMP.mkdir(exist_ok=True)
A=None
def one(arg):
 global A
 mode,idx,who,seed,n,side,tag,dump=arg
 m=public()[idx] if idx<10 else generate("handoff",idx)
 file=DUMP/f'{idx}_{who}_{seed}_{n}_{side}_{mode}_{tag if mode else "base"}.json'
 if file.exists():return json.loads(file.read_bytes())
 if A is None:A=Agent(SRC)
 if mode:
  from ablate22 import experiment
  if mode==22:
   import conveyor22 as c
   table=c.load(D/"conveyor22.npz")
   experiment=lambda e,o,old,mode:c.choose(e,o,old,table)
  def act(e,o):
   if not e.active: return experiment(e,o,OLD,mode)
   return OLD(e,o)
  Episode.act=act
 else:Episode.act=OLD
 k=kitchen(initial(m,1))
 allout=[]
 for i in (0,1):
  seeds=[seed+j*1337 for j in range(n)]
  obs=[initial(m,s)for s in seeds]
  for o in obs[1::2]:o['players'].reverse()
  z=[encode(k,o)for o in obs]
  use=[side==2 or bool(x[i]in k.feed)==side for x in z]
  if not any(use):continue
  a=A
  a.reset([s+1+i for s in seeds],i)
  if who.startswith('pg'):
   from lab21 import P12
   sys.path.insert(0,str(P12/'build/drift12'))
   import fixed
   fixed.D=V19/'build/validation'
   if who[2:]!='0':fixed.D=D.parents[1]/('lab4-v'+who[2:])/'build/validation'
   b=fixed.Fixed('adjusted',idx,[s+2-i for s in seeds],1-i)
  else:
   b=peer(who)
   b.reset([s+2-i for s in seeds],1-i)
  feed=[int(x[i] in k.feed)for x in z]
  trace=[[]for _ in z]
  cnt=[0]*n
  met=np.zeros((n,14),int)
  for t in range(400):
   u,v=a.act_batch(obs),b.act_batch(obs)
   for j,x in enumerate(z):
    if not use[j]:continue
    p,q=(v[j],u[j])if i else (u[j],v[j])
    y,r=step(k,x,p,q);z[j]=y
    if dump:trace[j].append((*x,int(p),int(q),int(r)))
    cnt[j]+=r
    obs[j]=decode(k,y,t+1)
    met[j,0]+=int(x[2+i]==3 and y[2+i]==1 and x[5]==y[5])
    met[j,1]+=int(x[3-i]==3 and y[3-i]==1 and x[5]==y[5])
    met[j,2]+=int(x[2+i]==5 and y[2+i]==9)
    met[j,3]+=int(x[3-i]==5 and y[3-i]==9)
    met[j,4]+=int(min(x[4])==0)
    met[j,5]+=int(max(x[4])<=20)
    met[j,6]+=int(x[2+i]==1)
    met[j,7]+=int(x[3-i]==1)
    met[j,8]+=int(x[2+i]==3)
    met[j,9]+=int(x[3-i]==3)
    met[j,10]+=int(x[2+i]==5)
    met[j,11]+=int(x[3-i]==5)
    met[j,12]+=int(x[2+i]==9)
    met[j,13]+=int(x[3-i]==9)
  for j,x in enumerate(z):
   if use[j]:allout.append([idx,who,seed,i,j,feed[j],cnt[j],met[j].tolist()])
  if dump:(DUMP/(file.stem+f'_{i}.trace')).write_text(json.dumps(trace))
 file.write_text(json.dumps(allout))
 print(mode,idx,who,[r[6]for r in allout],flush=True)
 return allout
def summarize(data):
 n0=data[0]
 for mi,v in data.items():
  assert [r[:6]for r in n0]==[r[:6]for r in v]
 for idx in sorted(set(r[0]for r in n0)):
  for side in [0,1]:
   ix=[i for i,r in enumerate(n0)if r[0]==idx and r[5]==side]
   if not ix:continue
   val=np.array([[v[i][6]for i in ix] for v in data.values()])
   print(idx,side,len(ix),val.sum(1)[0],(val-val[0]).sum(1)[1:],(val==0).sum(1),np.round(np.mean([n0[i][7]for i in ix],0),1))
 for who in sorted(set(r[1]for r in n0)):
   ix=[i for i,r in enumerate(n0)if r[1]==who]
   val=np.array([[v[i][6]for i in ix] for v in data.values()])
   print(who,len(ix),val.sum(1)[0],(val-val[0]).sum(1)[1:],(val==0).sum(1))
 v=np.array([[i[6]for i in s]for s in data.values()])
 print('summary',list(data),v.shape[1],v.sum(1),(v-v[0]).sum(1),(v>v[0]).sum(1),(v<v[0]).sum(1),(v==0).sum(1))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('tag')
 p.add_argument('-m',type=int,nargs='+',default=[2,3,8])
 p.add_argument('-p',nargs='+',default=['fjord','apricot','jasper','balanced','patient','oak','lagoon','lime','quartz'])
 p.add_argument('-s',type=int,default=993161)
 p.add_argument('-n',type=int,default=4)
 p.add_argument('-i',type=int,default=2)
 p.add_argument('-w',type=int,default=3)
 p.add_argument('-a',type=int,nargs='+',default=[0])
 p.add_argument('-d',action='store_true')
 a=p.parse_args()
 pool=mp.get_context('spawn').Pool(a.w)
 data={}
 for mode in a.a:
  jobs=[(mode,m,p,a.s,a.n,a.i,a.tag,a.d)for p in a.p for m in a.m]
  data[mode]=sum(pool.map(one,jobs,chunksize=1),[])
 pool.close();pool.join()
 (D/f'{a.tag}.json').write_text(json.dumps(dict(options=vars(a),data=data)))
 summarize(data)


