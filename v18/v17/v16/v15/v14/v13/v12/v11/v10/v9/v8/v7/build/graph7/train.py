import os,sys,time,subprocess,gzip,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]/'v6'
if not R.is_dir():R=D.parents[2]/'lab4-v6'
sys.path.insert(0,str(R/'src'))
from dynamics import initial
S=json.loads((R/'public-maps.json').read_bytes())
def run(i):
    t=time.perf_counter(); lines=[]
    for name in ('roll','extraq','style6'):
        for file in sorted((R/'logs').glob(f'{name}-{i}-*.json.gz')):
            d=json.loads(gzip.open(file).read())
            lines.extend(f"{d['style']} {entry}" for entry in d['plans'])
    assert lines
    g=S[i]['grid']
    q=f"{len(g[0])} {len(g)}\n"+'\n'.join(x.replace(' ','.') for x in g)+'\n'
    q+=f"{len(lines)} {depth} {gamma} {steps}\n"+'\n'.join(lines)+'\n'
    file=D/f'{tag}-{i}.bin'
    counts=subprocess.check_output([str(exe),str(file),str(style)]+(['176'] if tag=='safe' else []),input=q.encode()).decode().strip()
    data=np.fromfile(file,dtype=[('key','<u8'),('q','<f4'),('a','u1'),('_','V3')])
    data=data[np.argsort(data['key'])]
    output=D/f'{tag}-{i}.npz'
    np.savez_compressed(output,board=np.asarray(initial(S[i],0)['objects'],dtype='u1'),key=data['key'],q=data['q'].astype('f2'),a=data['a'])
    print(i,counts,'max',np.max(data['q']),'secs',round(time.perf_counter()-t,2),flush=True)
    return [i,counts]
if __name__=='__main__':
    tag,style,depth,gamma,steps=sys.argv[1:6]
    exe=D/('smooth.exe' if os.name=='nt' else 'smooth')
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-I',str(R/'src'),str(D/'smooth.cpp'),'-o',str(exe)],check=True)
    start=time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(run,map(int,sys.argv[6:])))
    (D/(tag+'.json')).write_text(json.dumps(dict(args=sys.argv[1:],stats=rows,seconds=time.perf_counter()-start)))



