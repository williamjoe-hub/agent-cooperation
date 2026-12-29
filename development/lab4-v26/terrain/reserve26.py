"""Skip an unaffected V25 trajectory only if the override never tries to act.

Outside the terminal-aisle control path, the new watcher depends solely on its
own past actions and observations. Replay a V25 episode until its first attempted
intervention. If there is none, the same result follows by induction.
"""
from bench import *
from work13 import area
from pressure26 import pockets
from cmp import stats
class Triggered(Exception):pass
class Quiet:
    def __init__(self,k,i):
        self.k=k;self.role=i
    @property
    def response(self):raise Triggered()
    def prior25(self,o):raise Triggered()
def activated(k,d,tag):
    name,_,mode=tag.partition('-')
    mod=importlib.import_module(name)
    mod.MODE=int(mode or 0)
    if name in ('tempest26','buoy26','anchor26','cadence26','broker26','grid26'):
        if mod.critical(k):return True
    elif area(k)==3 and pockets(k) and name not in ('recovery26','freeze26'):return True
    for v,tr in enumerate(d['traces']):
        e=Quiet(k,v//d['n'])
        ready=False
        for t,row in enumerate(tr):
            if not ready:
                if not row[9]:ready=True
                continue
            o=decode(k,row[:6],t)
            try:
                a=mod.choose(e,o,lambda e,o:row[6])
            except Triggered:
                return True
            assert row[6]==a
    return False
def work(jobs,peers,n,tags):
    print(audit_zip(),guard.mem(),flush=True)
    agent=submission.Agent(BASE)
    started=time.perf_counter()
    for j in ranges(jobs):
        k=core.kitchen(make(j,n)[0][0])
        for key in peers.split(','):
            who=partner(j,key)
            src=samplefile(j,who,n,'v25')
            if not src.exists():continue
            assert j<192 and j not in range(20,40)
            d=read(src)
            for tag in tags.split(','):
                dst=samplefile(j,who,n,tag)
                if dst.exists():continue
                safe()
                if not activated(k,d,tag):
                    row={**d,'tag':tag,'skipped_no_activation':True}
                    write(dst,row)
                    print(j,who,tag,'unchanged',flush=True)
                    continue
                r=run(agent,j,who,n,tag)
                print(j,who,tag,d['scores'],r['scores'],round(r['decision'],3),round(r['peak'],3),
                      round(time.perf_counter()-started,1),guard.mem(),flush=True)
        purge()
if __name__=='__main__':work(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])













