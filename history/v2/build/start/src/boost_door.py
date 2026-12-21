"""Extra offline rollouts for maps with two asymmetric recipes of travel."""
import argparse
import offline
from offline import *

def jobs(idx,n,width):
    for i in range(n):
        rng=np.random.default_rng([61984,idx,i])
        par=rng.uniform([.143,.13,.108,.055,.011,.008,.000,.03,.176,.562,.15,.30],
                        [.204,.16,.244,.125,.021,.044,.00029,.145,.255,.768,.83,.98])
        yield idx,width,5513+i,par.tolist()

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--idx',type=int,default=7)
    a.add_argument('--n',type=int,default=144)
    a.add_argument('--width',type=int,default=896)
    a.add_argument('--workers',type=int,default=4)
    a.add_argument('--name',default='door')
    args=a.parse_args()
    offline.BIN=BIN.with_name('door'+BIN.suffix)
    subprocess.run(['g++','-std=c++17','-O3','-march=native',str(SRC/'door.cpp'),'-o',str(offline.BIN)],check=True)
    begin=time.time()
    rows=[]
    with ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(one,jobs(args.idx,args.n,args.width)):
            print(r['seed'],r['orders'],r['delivers'],round(time.time()-begin,2),flush=True)
            if r['orders']>=12:rows.append(r)
    (ROOT/'logs'/f'{args.name}.json').write_text(json.dumps(dict(rows=rows,seconds=time.time()-begin)))
if __name__=='__main__': main()
