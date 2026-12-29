from record26 import *
from collections import Counter
from pick2 import propose
def pressure(k):
    base=k.onions+k.plates+k.pots+k.goals
    count={c:sum(v==1 for v in k.dist[c].values())for c in base+k.counters}
    volume=sum(count[c]for c in base)
    walls=len([q for q in k.counters if count[q]>=2])
    plans=propose(k)
    extra=sum(sum(count[c] for c,h in setting)for setting,n in plans)
    degree=sum(1 for c in k.floor if sum(x in k.floor for x in (c+1,c-1,c+k.w,c-k.w))>=3)
    distinct=len({c%k.w for c in k.counters if count[c]>=2})
    weight=volume*7+len(k.floor)+1.8*extra+1.5*walls+degree*0.4+distinct*1.7
    return tuple(round(float(x),1) for x in (weight,volume,len(k.floor),extra,walls,degree,distinct))
def severe(lo=450,hi=547):
    cases={}
    for j in range(lo,hi):
        if j%5 not in (0,1,3):continue
        f,m,ss=scene(j);spec=generate(f,m)
        k=kitchen(initial(spec,ss[0]))
        cases[j]=pressure(k)
    for v in (0,1,3):
        ids=sorted((j for j in cases if j%5==v),key=cases.get,reverse=True)
        print(v,[(j,cases[j])for j in ids[:4]])
    return cases
if __name__=='__main__':severe()

