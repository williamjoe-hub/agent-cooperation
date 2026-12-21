"""Run a separate late-trigger variant. Use only 3 worker processes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bench import job,HERE,hashlib,json,summarize,time,argparse,ProcessPoolExecutor
import guard,alley
alley.propose=guard.propose

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument('--n',type=int,default=4)
    a.add_argument('--seed',type=int,default=3201400)
    a.add_argument('--maps',nargs='+',type=int,default=[61310])
    a.add_argument('--roles',nargs='+',type=int,default=[0])
    a.add_argument('--styles',nargs='+',default=['team','rush'])
    a.add_argument('--name',default='late')
    a.add_argument('--workers',type=int,choices=[1,2,3],default=1)
    arg=a.parse_args();t=time.perf_counter()
    tasks=[(s,arg.seed+i*100,p,r,arg.n,['guard']) for i,s in enumerate(arg.maps) for p in arg.styles for r in arg.roles]
    if arg.workers==1:
        rows=list(map(job,tasks))
    else:
        with ProcessPoolExecutor(arg.workers) as pool:rows=list(pool.map(job,tasks))
    base=json.loads((HERE/('fresh.json' if len(arg.maps)>1 else 'pilot.json')).read_bytes())['rows']
    for row in rows:
        paired=next(b for b in base if all(b[f]==row[f] for f in ('specid','seeds','partner','role')))
        row['result']['v5']=paired['result']['v5']
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'bench.py',HERE/'alley.py',HERE/'guard.py']}
    out=dict(config=vars(arg),hashes=hashes,rows=rows,summary=summarize(rows,['v5','guard']),seconds=time.perf_counter()-t)
    (HERE/(arg.name+'.json')).write_text(json.dumps(out,indent=1))

