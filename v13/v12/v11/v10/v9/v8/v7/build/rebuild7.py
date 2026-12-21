"""Rebuild from the verified V6 archive and the logged selection trials.
Run from a clean extraction. No network access is required.
"""
from pathlib import Path
import os, sys, subprocess
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
def run(group,command):
    args=command.split()
    path=ROOT/'build'/group/(args.pop(0)+'.py')
    print('Rebuilding',path.relative_to(ROOT),*args,flush=True)
    subprocess.run([sys.executable,'-E','-B',str(path),*args],cwd=ROOT,check=True)

def main():
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
        os.environ[k]='1'
    run('','recheck7')
    run('self7','merge --out skills7')
    run('graph7','train smooth 0 2 0.993 480 9 7 4 3 6 8 1 2 5 0')
    run('graph7','train safe 0 2 0.993 480 7 9 8 3 1 4 6 2')
    run('graph7','choose7')
    run('graph7','choose7 --final')
    run('graph7','verify7')
    run('orbit7','choose7')
    run('','recheck7 --rebuilt')
    print('All generated model arrays match the frozen source.')
if __name__=='__main__':main()
