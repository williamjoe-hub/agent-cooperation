"""One-pot counterfactual. No need for trajectories in this small state space."""
from input22 import *
from concurrent.futures import ThreadPoolExecutor
def train(job):
    name,group,style=job
    path=D/'train'/f'{name}0_{group}'
    args=[D/('horizon22.exe' if os.name=='nt' else 'horizon22'),path,group,480000,style,2,10.55,.995,.42,520]
    start=time.perf_counter()
    proc=subprocess.run(list(map(str,args)),input=prepare('0',makepool()),capture_output=True,check=True)
    print(name,time.perf_counter()-start,proc.stdout.decode().splitlines()[-1],flush=True)
    save(path.with_suffix('.json'),dict(args=[str(x) for x in args[2:]],data=sha(path.with_suffix('.data')),log=proc.stdout.decode().splitlines()))
if __name__=='__main__':
    if not (D/('horizon22.exe' if os.name=='nt' else 'horizon22')).exists():compile_policy('horizon22')
    with ThreadPoolExecutor(2)as pool:list(pool.map(train,[('cool',0,-2),('bring',0,1),('macro',1,-1)]))
