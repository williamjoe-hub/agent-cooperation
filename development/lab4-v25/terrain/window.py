from bench import *
from lastcall24 import trips
from collections import Counter
def describe(j,who,n):
    d=read(samplefile(j,who,n,CONTROL))
    k=core.kitchen(initial(d['layout'],21000002))
    seen=[]
    for m,tr in enumerate(d['traces']):
        i=m//n
        last=max((t for t,x in enumerate(tr)if x[8]),default=-1)
        candidates=[]
        for t in range(max(last+1,350),400):
            z=tr[t][:6]
            if z[3-i]in(5,9):continue
            opt=trips(k,z,i)
            if not opt:continue
            best=min(map(len,opt.values()))
            if best<=400-t:
                candidates.append((t,best,400-t-best,z[2+i],z[3-i]))
        seen.append(candidates[0] if candidates else ())
    return seen
def main(js,pool):
    groups=Counter();wins=Counter();count=Counter()
    for j in ranges(js):
        if j%5==3:continue
        for p in pool.split(','):
            who=partner(j,p)
            seen=describe(j,who,2)
            family=FAMILIES[j%5]
            count[family]+=len(seen)
            vals=[x for x in seen if x]
            groups[family]+=len(vals)
            wins[family]+=sum(x[2]>=4 for x in vals)
            if vals:print(j,who,vals)
        purge()
    print(dict(count),dict(groups),dict(wins))
if __name__=='__main__':main(*sys.argv[1:3])

