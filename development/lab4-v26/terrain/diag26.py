from validation26 import *
from aisle_guard26 import pockets
from district25 import speed
from collections import Counter
def analyze(j):
    k=core.kitchen(make(j,1)[0][0])
    print('Map',j,'critical',critical(k),'speed',speed(k),'lanes',[(g,max(depth.values()),f)for g,_,depth,d,e,f in pockets(k)],'/'.join(map_for(j)['grid']).replace(' ','.'))
    for src in sorted((D/'samples'/'v25').glob(f'{j:03d}-*.dat')):
        d=read(src)
        cand=samplefile(j,d['who'],d['n'],TAG)
        if not cand.exists():cand=samplefile(j,d['who'],d['n'],'buoy26-0')
        b=read(cand) if cand.exists()else None
        votes=[]
        for v,tr in enumerate(d['traces']):
            r=mod.Watch()
            ready=False
            diff=None
            peaks=Counter()
            when=()
            for t,row in enumerate(tr):
                if not ready:
                    if not row[9]:ready=True
                    continue
                r.update(k,row[:6],v//d['n'])
                avail=r.available()
                if b is not None and row[6]!=b['traces'][v][t][6]and diff is None:diff=(t,r.risk,r.dry,r.silent,r.backlog,min(r.fail),avail)
                r.last=row[6]
                if avail:
                    for name in ('dry','silent','backlog','risk','still','clash'):
                        peaks[name]=max(peaks[name],getattr(r,name))
            votes.append((d['scores'][v],b['scores'][v]if b else '-',diff,tuple(peaks[name]for name in ('dry','silent','backlog','risk','still','clash'))))
        print(d['who'],votes)
if __name__=='__main__':
    for j in ranges(sys.argv[1]):
        assert j<192 and j not in range(20,40)
        analyze(j);purge()

