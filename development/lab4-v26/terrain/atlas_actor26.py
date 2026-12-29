"""Fit two fresh disjoint collections of neural partners for the confirmation set."""
from bench import guard,purge,time,ranges
from contextlib import redirect_stdout
from pathlib import Path
import sys
def train(run,start,end):
    t=time.perf_counter()
    if run=='pro':
        from pros import fit
    else:
        from actors import fit
    with Path('actors',f'calibration-{run}.log').open('a',encoding='utf8')as sink:
        for j in range(start,end):
            assert 192<=j<256
            guard.pause()
            with redirect_stdout(sink):
                if run=='pro':fit(j,(j+j//4)%3,16,40)
                else:fit(j,True)
            purge()
            sink.flush()
            print('STATUS',run,j,'ready',round(time.perf_counter()-t,1),guard.mem(),flush=True)
if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

