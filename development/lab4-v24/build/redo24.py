"""Retrain the deployed variable-duration PPO modules in a separate directory."""
from rebuild24 import *
def main():
    restore()
    sys.path.insert(0,str(D/'macro'))
    import train25 as tr
    import numpy as np
    tasks=['cross','piers','market']
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    a=p.parse_args()
    root=D/'macro'
    for name in tasks:
        info=json.loads((root/name/'current.json').read_bytes())
        for filename,x in info['code'].items():
            loc=(D/'active' if filename=='gym24.cpp'else root)/filename
            assert sha(loc)==x,loc
        for m,rows in info['teachers'].items():
            pool=tr.pool(int(m),info['config']['kind'])
            assert len(rows)==len(pool)
            for c,row in zip(pool,rows):
                assert sha(c)==row['digest'],str(c)
        print('Training inputs and sources verified',name,info['steps'],flush=True)
    if not a.train:return
    exe=root/('invent24.dll'if os.name=='nt'else'invent24.so')
    compiler=['g++','-std=c++17','-O3','-ffast-math','-fno-strict-aliasing','-march=haswell','-static'if os.name=='nt'else'-fPIC','-shared',str(root/'invent24.cpp'),'-o',str(exe)]
    subprocess.run(compiler,cwd=R,check=True)
    out={}
    for name,epoch in zip(tasks,[500,800,600]):
        args=json.loads((root/name/'current.json').read_bytes())['config']
        run='retrained/'+name
        opts=['build/macro/train25.py',run,*args['maps']]
        for k,v in args.items():
            if k in ('out','maps','check')or v is None:continue
            if k=='load':v='retrained/'+v
            opts.append('--'+k);opts.extend(v if isinstance(v,list)else [v])
        execute(*opts)
        source=root/run/f'net{epoch}.npz'
        old=root/name/f'net{epoch}.npz'
        with np.load(source)as x,np.load(old)as y:
            diff=max(float(np.max(np.abs(x[k]-y[k])))for k in 'AaBbCc')
            for k in 'AaBbCc':out[f'{name}{epoch}_{k}']=x[k]
        print('training',run,'maximum absolute weight difference',diff,flush=True)
    np.savez_compressed(root/'retrained/cooks25.npz',**out)
    print('Actor written to build/macro/retrained/cooks25.npz. The frozen submission is unchanged.')
if __name__=='__main__':main()
