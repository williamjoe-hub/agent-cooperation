"""Offline macro-action search for public multi-room cooperative kitchens.

Reproduction from the project directory:
  python src/boost_relay.py --mode 0
  python src/boost_relay.py --mode 1 --n 36 --near --width 20480 --name relay_extra
  python src/boost_relay.py --mode 2 --n 25 --near --width 32768 --name relay_final
Each trial is checked by offline.one against the Python transition model.
"""
import os
import offline
from offline import ROOT,SRC,MAPS,ThreadPoolExecutor,one,subprocess,json,np,time,argparse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--width',type=int,default=4096)
    p.add_argument('--n',type=int,default=60)
    p.add_argument('--name',default='relay')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--skip-compile',action='store_true')
    p.add_argument('--near',action='store_true',help="Choose nearby public initial states generated from RNG seeds.")
    p.add_argument('--mode',type=int,default=0,choices=[0,1,2])
    args=p.parse_args()
    os.environ["LAB4_RELAY_MODE"]=str(args.mode)
    offline.BIN=offline.BIN.with_name('relay'+offline.BIN.suffix)
    offline.BIN.parent.mkdir(exist_ok=True)
    if not args.skip_compile:
        subprocess.run(['g++','-std=c++17','-O3','-march=native',str(SRC/'relay.cpp'),'-o',str(offline.BIN)],check=True)
    t=time.perf_counter()
    jobs=[]
    seeds={}
    if args.near:
        for i,spec in enumerate(MAPS):
            if spec['family']!='multiroom': continue
            from dynamics import initial, encode
            from core import kitchen
            k=kitchen(initial(spec,0))
            seeds[i]=[]
            seed=0
            while len(seeds[i])<args.offset+args.n:
                a,b,*_=encode(k,initial(spec,seed))
                if min(k.dist[k.onions[0]][a],k.dist[k.onions[0]][b])<=2 and abs(a//4%k.w-b//4%k.w)>=2:
                    seeds[i].append(seed)
                seed+=1
    for j in range(args.offset,args.offset+args.n):
        for i,spec in enumerate(MAPS):
            if spec["family"]!="multiroom":continue
            rng=np.random.default_rng([i,j,3201])
            params=[13.4,16.2,6,6.2,.13,2,.003,4]
            if j%3:
                params=rng.uniform([12.4,14.8,4.5,4.5,.02,.2,.000,2],
                                   [14.2,17.0,7.2,7.0,.24,3.5,.006,5.4]).tolist()



            jobs.append((i,args.width,seeds[i][j] if args.near else 7131+j,params))
    rows=[]
    with ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(one,jobs):
            print(r['idx'],r['seed'],r['orders'],r['delivers'],round(time.perf_counter()-t,1),flush=True)
            if r['orders']>0:rows.append(r)
    (ROOT/'logs').mkdir(exist_ok=True)
    (ROOT/'logs'/f'{args.name}.json').write_text(json.dumps(dict(rows=rows,seconds=time.perf_counter()-t,mode=args.mode)))
if __name__=='__main__':main()
