"""Single-worker full-cache paired evaluation, invoked inside the rooms directory."""
from pathlib import Path
import os,subprocess,sys,ctypes
from tabulate import SAMPLED
D=Path(__file__).resolve().parent
def call(*args):
    if os.name=='nt' and args[0]=='assay.py':
        status=(ctypes.c_uint64*8)()
        status[0]=ctypes.sizeof(status)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        print('available commit MiB',status[4]//1048576,flush=True)
        if status[4]<2**31:
            print('Pause before model load. Rerun this command to reuse finished conditions.',flush=True)
            raise SystemExit(72)
    p=[sys.executable,'-B',*args]
    print('run',*p,flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMP=str(D/'tmp'),TEMP=str(D/'tmp'))
    subprocess.run(p,cwd=D,env=env,check=True)
def main(tags):
    names={'holdwarm':['check','garden'],'reserve':['reserve'],'sampled':list(SAMPLED),'rules':['rules']}
    for group in tags:
        assert group in names
        options=['--names',*names[group],'--n','12','--seed','56391857','--stride','18913','--complete']
        for mode in ('base','delta','supper'):
            call('assay.py','postcard','--modes',mode,*options)
        call('tabulate.py','postcard',group)
        if group=='reserve':
            for g in ('distance','pose','direct'):call('tabulate.py','postcard',g)
        if group=='holdwarm':
            for g in ('check','garden'):call('tabulate.py','postcard',g)
if __name__=='__main__':main(sys.argv[1:] or ['holdwarm','reserve','sampled','rules'])
