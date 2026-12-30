"""Recheck event-solver minima in public deterministic transitions."""
from check30 import *
def test(pattern):
 f=next(HERE.glob(pattern))
 record=json.loads(f.read_text());m=record['m'];g=record['goal']
 k,layout,data=problems(m,record['geo'],g);best=record['best'];cnt=0;exact=0
 lines=f.with_suffix('.out').read_text(encoding='ascii').splitlines()
 assert len(lines)==len(data)
 for poses,line in zip(data.values(),lines):
    a,score,goal,due,_,*commands=line.split()
    if int(due)!=best:continue
    assert commands,(f.name,poses,len(line))
    for u,v in poses:
        z=(u,v,1,1,(23,23),());times=[]
        for i,c in enumerate(commands[0],1):
            z,r=step(k,z,*divmod(ord(c)-48,6));times.extend([i]*r)
        assert len(times)==g and times[-1]==best,(f.name,poses,times,best)
        cnt+=1
        if times[-1]<=400:exact+=1
 print(f.name,'min',best,'goal',g,'raw verified min',cnt,'<=400',exact)
for pattern in sys.argv[1:]:test(pattern)
