"""Run one short experiment in a shared worker slot without exceeding the machine's memory budget."""
import sys,os,ctypes,msvcrt,subprocess,time,random
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
os.environ['TEMP']=os.environ['TMP']=str(root/'temp')
def free():
 mem=(ctypes.c_uint64*8)();mem[0]=ctypes.sizeof(mem)
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(mem):raise OSError()
 return mem[4]//1048576
def run():
    t=time.perf_counter()
    while time.perf_counter()-t<600:
        if (root/'temp/PAUSE').exists():return 42
        n=int((root/'temp/slots').read_text(encoding='ascii').strip())
        for i in range(n):
            with (root/f'temp/unit{i}').open('a+b')as f:
                f.seek(0)
                try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                except OSError:continue
                if free()<3600:break
                args=sys.argv[1:]
                cmd=args[1:] if args[0]=='--exec' else [sys.executable,'-E','-B','-X','utf8','-u',*args]
                print('unit',i,'commit available',free(),'MiB',flush=True)
                return subprocess.call(cmd)
        time.sleep(3+random.random())
    print('capacity busy, leave the test to the coordinator');return 86
if __name__=='__main__':sys.exit(run())
