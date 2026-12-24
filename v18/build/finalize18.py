"""Consolidate separately evaluated panels only after checking the exact archive digest."""
from pathlib import Path
import hashlib,sys,time,json,subprocess
D=Path(__file__).resolve().parent
R=D.parent
sig=hashlib.sha256((R/'oj.zip').read_bytes()).hexdigest()
def ready(p):
    try:
        j=json.loads(p.read_bytes())
        return any(j.get(k)==sig for k in ('archive','archive_sha256'))
    except (FileNotFoundError,ValueError):return False
def run(name):
    print('Running',name,flush=True)
    subprocess.run([sys.executable,'-E','-B',str(D/(name+'18.py'))],cwd=R,check=True)
if __name__=='__main__':
    begin=time.monotonic()
    remaining={'recheck':['src-fresh'],'scores':['src-fresh','src-mix'],'replays':['hold-src','@v18'],
               'contrast':['hold-src','outside-src','@blind-v18'],
               'guard':['hold-src','outside-src','@reserve-v18','src-fresh','src-mix','reserve-src']}
    final=['verify','pinned-fresh','cold18','reserve-src','rooms-src']
    def ok(x):
        path=D/'validation'/(x[1:]+'.json') if x.startswith('@') else R/'logs'/(x+'.json')
        return ready(path)
    while remaining or not all(ok(x)for x in final):
        for job,x in list(remaining.items()):
            if all(ok(t) for t in x):
                run(job)
                remaining.pop(job)
        if '--wait' not in sys.argv:break
        if time.monotonic()-begin>720:raise TimeoutError(remaining)
        time.sleep(4)
    assert not remaining and all(ok(x)for x in final)
    for job in ['notes','deliver','audit']:run(job)
