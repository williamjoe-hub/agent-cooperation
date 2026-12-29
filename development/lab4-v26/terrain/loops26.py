"""Additional novel ring cases. This diagnostic never changes the tested source."""
from bench import *
from contextlib import redirect_stdout
INDEX=range(803,899,4)
CASE='803:899:4'
def train():
    from moreloop26 import fit
    t=time.perf_counter()
    with (D/'actors'/'newloops.log').open('a',encoding='utf8')as f:
        for j in INDEX:
            guard.pause()
            with redirect_stdout(f):
                fit(j,(j//4)%3,16,36)
            purge()
            f.flush()
            print('LOOP',j,'actor',round(time.perf_counter()-t,1),guard.mem(),flush=True)
def control(groups):
    print(audit_zip(),guard.mem(),flush=True)
    t=time.perf_counter()
    agent=submission.Agent(BASE)
    for j in INDEX:
        for g in groups.split(','):
            d=run(agent,j,partner(j,g),1,CONTROL)
        purge()
        print('LOOP',j,groups,'ready',round(time.perf_counter()-t,1),guard.mem(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    else:control(sys.argv[1])



