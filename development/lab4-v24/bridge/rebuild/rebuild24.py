"""Rebuild both finite-horizon relays from local public-board inputs.
Run with Python 3.11, NumPy 2.2.6 and g++ from this directory.
The working folder this script creates contains all large scratch tables.
"""
import argparse,hashlib,os,shutil,subprocess,sys
from pathlib import Path
D=Path(__file__).resolve().parent
EXPECTED={
    'stove24.npz':'90948ff37b6c69923f67b14285a3527d47cd95f7cc7c4c94f806a29c2e669761',
    'circuit24.npz':'d891b0b74c858a22a4a748febc3a5370eafe7af212c7bb9be527f5ca9e013d5d'}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=D/'results')
    ap.add_argument('--only',choices=('stove','circuit','both'),default='both')
    opt=ap.parse_args()
    work=opt.out.resolve()
    work.mkdir(parents=True,exist_ok=True)
    if work==D:raise ValueError('Use a separate working directory')
    env=os.environ.copy()
    for k in ['PENALTY','PRIOR']:env.pop(k,None)
    env.update(TMP=str(work),TEMP=str(work),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    for name in ('project24.py','pack24.py','pack_short24.py','atlas.in','atlas.pg','atlas.nn','short24.in'):
        shutil.copyfile(D/name,work/name)
    def run(args,src=None,prior=None):
        print(' '.join(map(str,args)),flush=True)
        context=env.copy()
        if prior is not None:context.update(PRIOR=prior)
        with (work/src if src is not None else Path(os.devnull)).open('rb')as f:
            subprocess.run(list(map(str,args)),cwd=work,env=context,stdin=f,check=True)
    def exe(tag):
        file=work/(tag+'.exe')
        run(['g++','-O3','-std=c++17','-static','-march=haswell','-ffast-math','-fno-strict-aliasing',D/(tag+'.cpp'),'-o',file])
        return file
    def py(name,*args):run([sys.executable,'-B','-X','utf8',name,*args])
    def record(file):
        sha=hashlib.sha256((work/file).read_bytes()).hexdigest()
        print(file,sha,'verified'if sha==EXPECTED[file]else'differs from reference toolchain',flush=True)
    if opt.only in ('circuit','both'):
        short=exe('short24')
        for i in range(2):
            run([short,'shA'+str(i),i,.76,.045,200,42,.9988],'short24.in')
        py('pack_short24.py','shA','shA')
        record('circuit24.npz')
    if opt.only in ('stove','both'):
        atlas,drop,latch=[exe(n)for n in ('atlas24','drop24','latch24')]
        for side in range(2):
            run([atlas,f'a2{side}0',side,0,2,165,49,.9985],'atlas.in')
            # Only the conditional probabilities and pose identifiers are consumed.
            run([drop,f'b4{side}0',side,0,4,1,0,.9992],'atlas.in')
            run([latch,f'c0{side}0',side,0,0,1,0,.9992],'atlas.in')
            py('project24.py',4,side)
            tag=f'c4{side}0'
            run([latch,tag,side,0,4,199,43,.9992],'atlas.in',tag+'.prior')
        py('pack24.py')
        record('stove24.npz')
if __name__=='__main__':main()

