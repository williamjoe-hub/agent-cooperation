"""Exactly skip base trajectories when the rescue policy never acts differently."""
from bench import *
from freeze26 import escape
from concert26 import Member
def trigger(d):
    k=core.kitchen(make(d['j'],d['n'])[0][0])
    for e,tr in enumerate(d['traces']):
        i=e//d['n']
        r=Member()
        off=False
        for tick,row in enumerate(tr):
            if not off:
                if not row[9]:off=True
                continue
            z=row[:6]
            r.learn(k,z,i)
            a=escape(k,z,i,r,400-tick,0)
            if a is not None:return True
            r.last=row[6]
    return False
def runblock(start,groups,n):
    t=time.perf_counter()
    agent=submission.Agent(BASE)
    count=0
    for j in ranges(start):
        for group in groups.split(','):
            who=partner(j,group)
            src=samplefile(j,who,n,'v25')
            dest=samplefile(j,who,n,'freeze26-0')
            if not src.exists()or dest.exists():continue
            d=read(src)
            if not trigger(d):
                d['skipped_no_activation']=True
                write(dest,d)
            else:
                new=run(agent,j,who,n,'freeze26-0')
                print(j,who,d['scores'],new['scores'],round(new['decision'],2),round(time.perf_counter()-t,1),guard.mem(),flush=True)
                count+=1
        purge()
    print('end',count,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':runblock(sys.argv[1],sys.argv[2],int(sys.argv[3]))

