"""Run only the locked groups and use a single active evaluator."""
from venue import prepare,HOLD,ARMS,CONFIG
from tally import SETS
from pathlib import Path
import os,subprocess,sys,ctypes
D=Path(__file__).resolve().parent
def invoke(*args):
    if os.name=='nt':
        info=(ctypes.c_uint64*8)()
        info[0]=ctypes.sizeof(info)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info))
        print('available commit MiB',info[4]//1048576,flush=True)
        if info[4]<2**31:
            print('Resume this command after memory pressure falls.',flush=True)
            raise SystemExit(72)
    env=dict(os.environ,TMP=str(D/'tmp'),TEMP=str(D/'tmp'),OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    print('run',*args,flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=D,env=env,check=True)
def main(groups):
    prepare()
    for g in groups:
        assert g in ('harbor','marina','sampled','rules')
        opts=('--names',*SETS[g],'--n',str(CONFIG['episodes_per_role']),'--seed',str(CONFIG['initial']),'--stride',str(CONFIG['stride']),'--complete')
        for mode in ARMS:
            invoke('observe.py',HOLD,'--modes',mode,*opts)
        invoke('tally.py',g)
        if g=='marina':invoke('tally.py','mdist','mpose','mdirect')
if __name__=='__main__':main(sys.argv[1:] or ['harbor','marina','sampled','rules'])

