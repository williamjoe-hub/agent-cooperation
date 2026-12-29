"""Collect fresh V25 controls while hiding their scores until a new candidate is sealed."""
from bench import *

def collect(jobs,peers,n):
    print(audit_zip(),guard.mem(),flush=True)
    agent=submission.Agent(BASE)
    started=time.perf_counter()
    for j in ranges(jobs):
        assert j in range(192,256)
        for key in peers.split(','):
            d=run(agent,j,partner(j,key),n,CONTROL)
        purge()
        print('STATUS',j,'ready',round(time.perf_counter()-started,1),guard.mem(),flush=True)
if __name__=='__main__':
    collect(sys.argv[1],sys.argv[2],int(sys.argv[3]))

