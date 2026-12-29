from nextfront import *
import subprocess,ctypes,os
class Mem(ctypes.Structure):
    _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[(k,ctypes.c_uint64)for k in (
        'physical','free','commit','available','virtual','vfree','ext')]
def available():
    r=Mem();r.length=ctypes.sizeof(r)
    return ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(r))and int(r.available/2**20)
def runprofile(prefix,trial,reference,lim=3,delay=0):
    for i,(board,mode,extras)in enumerate(trial):
        if available()<2300:print("Memory pause",available(),flush=True);break
        src=Path(prefix+'_'+str(i)+'_'+board)
        rows=list(future(reference))
        if not rows:return
        txt=Path(board+'.in').read_text().strip()+'\n'+str(len(rows))+'\n'+'\n'.join(' '.join(map(str,r))for r in rows)+'\n'
        src.with_suffix('.in').write_text(txt)
        goal=src.with_suffix('.txt')
        with src.with_suffix('.log').open('wb')as f:
            res=subprocess.run([str(Path('gfront.exe').absolute()),'15','400',str(mode),'0',str(goal),str(delay),str(extras),str(lim),'1'],input=txt.encode(),stdout=subprocess.PIPE,stderr=f)
        print(src,res.returncode,res.stdout.decode(),flush=True)
        if goal.exists()and goal.stat().st_size and readtrail(goal)[0]==15:
            details(goal)
            reference.append(str(goal))
    print('best source',reference,flush=True)
if __name__=='__main__':
    prefix=sys.argv[1]
    specs=[(f'shelf{i}',int(sys.argv[2]),1)for i in sys.argv[3].split(',')]
    runprofile(prefix,specs,sys.argv[4:])
