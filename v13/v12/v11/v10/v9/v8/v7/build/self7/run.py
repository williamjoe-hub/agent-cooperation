from pathlib import Path
import sys,os,time,json,random,subprocess,argparse
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
R=D.parents[1]
S=R/"v6/src"
if not (S/"search.cpp").is_file():S=R.parent/"lab4-v6/src"
if not (S/"search.cpp").is_file():S=R.parent/"lab4-v6/src"
sys.path.insert(0,str(S))
from core import kitchen
from dynamics import initial,step
maps=json.loads((S.parent/'public-maps.json').read_bytes())
exe=D/('flows.exe' if os.name=='nt' else 'flows')
def one(task):
 idx,n,width,goal=task
 now=time.perf_counter();m=maps[idx]
 k=kitchen(initial(m,0))
 quota=goal or {4:17,7:14,9:13,8:12,1:19,6:16,5:13,2:19}[idx]
 rng=random.Random(72719+int(n)+idx*100)
 if idx==7:
  start=rng.choice([(79,43),(79,95),(79,83),(79,187),(79,49),(79,41)]) if n>2 else (79,41)
  params=[17.0,12.9,.23,6.3,10.3,8.0,6.0,16,4,.6,3,1.5,.001]
 elif idx==9:
  start=rng.choice([(43,55),(43,91),(43,127),(43,130)]) if n else (43,55)
  params=[16.9,14.2,.075,7.1,6.5,8.,7.5,12,5.35,.55,4,2.8,.001]
 elif idx==8:
  start=(187,203)
  params=[13.2,16.3,.20,4.3,7.5,7.8,4.0,15,4,.6,4,2,.001]
 else:
  start=(54,113) if idx==4 else (119,145) if idx==6 else (52,66) if idx==5 else (48,32) if idx==1 else (44,32)
  params=[14.4,14.7,.23,5.4,7.6,5.6,6.2,14,4,.6,3,2.6,.001]
 if n:
  params=[v*rng.uniform(.7,1.3) for v in params]
  params[0]=rng.uniform(14.5,19.0)
  params[1]=rng.uniform(10.5,15.8)
 if idx==7 and n>=20:
  start=rng.choice([(79,41),(79,83),(79,95),(79,43),(79,79-4*9+1)])
  params=[16.163,13.731,.161,5.187,10.31,6.883,6.372,11.54,3.756,.634,3.668,1.131,.000723]
  if n>=36:params=[v*rng.uniform(.90,1.10) for v in params]
 if n%2:start=start[::-1]
 if any(s not in k.moves for s in start):return
 payload=f"{k.w} {len(m['grid'])}\n"+'\n'.join(l.replace(' ','.') for l in m['grid'])+f"\n{width} 400 {n} {start[0]} {start[1]} {idx} {quota} {rng.randrange(100)}\n"+' '.join(map(str,params))+'\n'
 out=subprocess.check_output([exe],input=payload.encode()).decode().split()
 if len(out)<2 or out[1]=='-':
  print('failed',idx,n,out,flush=True)
  return
 path=out[1]; z=(*start,1,1,(23,23),());times=[]
 for i,(a,b) in enumerate(zip(path[::2],path[1::2])):
  z,r=step(k,z,int(a),int(b));times.extend([i+1]*r)
 sec=round(time.perf_counter()-now,2)
 print(idx,n,start,len(times),times[-4:],sec,flush=True)
 return dict(index=idx,n=n,width=width,quota=quota,start=start,times=times,path=path,seconds=sec,input=payload)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--maps',nargs='+',type=int,default=[7,9,4,8])
 p.add_argument('--width',type=int,default=2700);p.add_argument('--goal',type=int,default=0)
 p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=5);p.add_argument('--jobs',type=int,default=5)
 p.add_argument('--name',default='pilot');p.add_argument('--compile',action='store_true')
 args=p.parse_args()
 if args.compile:subprocess.run(['g++','-std=c++17','-O3','-march=native','-I'+str(S),str(D/'flows.cpp'),'-o',str(exe)],check=True)
 with ThreadPoolExecutor(args.jobs) as pool:
  rows=list(pool.map(one,[(i,j,args.width,args.goal) for j in range(args.start,args.start+args.n) for i in args.maps]))
 (D/(args.name+'.json')).write_text(json.dumps(dict(args=vars(args),rows=[r for r in rows if r]),indent=2))






