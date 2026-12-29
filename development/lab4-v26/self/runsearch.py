"""Batch run selected offline geometries and validate every candidate in dynamics."""
from setup26 import *
from verify25 import verify, run, outputs
import argparse, io, traceback, shlex, subprocess, re
def runline(line):
    parts=shlex.split(line)
    name=parts.pop(0)
    m=int(parts.pop(0))
    goal=int(parts.pop(0))
    layout=parts.pop(0)
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',default='skill')
    parser.add_argument('--ticks',default='0,4,8,12,16,20,30,40,60')
    for flag,v in [('food',2),('dishes',2),('early',23),('lag',50),('limit',4),('cap',3500000),('tol',100)]:parser.add_argument('--'+flag,type=int,default=v)
    parser.add_argument('--filter',action='store_true')
    parser.add_argument('--solver',default='solve25')
    parser.add_argument('--beam',nargs='*')
    a=vars(parser.parse_args(parts))
    a['ticks']=set(map(int,a['ticks'].split(',')))
    solver=a.pop('solver')
    extra=a.pop('beam')or []
    cap=a.pop('cap')
    tol=a.pop('tol')
    print('run',line,flush=True)
    power()
    run(name,m,goal=goal,setting=layout,**a)
    power()
    with (WORK/(name+'.log')).open('w',encoding='utf8')as f:
        result=subprocess.run([str(OLD/(solver+'.exe')),name+'.in',name+'.out',str(cap),str(goal+1),str(tol),*extra],stderr=f,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
    rows=(WORK/(name+'.log')).read_text().splitlines()
    if result.returncode:
        print('failed',name,' '.join(rows[-2:]),flush=True)
        return
    print('info',name,' '.join(row for row in rows if row.startswith(('done','reported'))),flush=True)
    verify(name)

if __name__=='__main__':
    for path in sys.argv[1:]:
        for line in Path(path).read_text().splitlines():
            if not line or line.startswith('#'):continue
            try:runline(line)
            except Exception:traceback.print_exc()


