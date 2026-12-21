from inspect12 import *
from sync12 import improve
from coord import load_library,connect
from collections import Counter
def run(idx):
    k,z,times,mv=next(skills(idx));g=tuple(map(tuple,initial(maps[idx],0)['objects']))
    entries=load_library(R/'base/skills.npz')[g]
    extra=load_library(D/'cycle12.npz')[g]
    hist=Counter();opening=Counter();out=[]
    for s in k.moves:
        for t in k.moves:
            if s//4==t//4:continue
            start=(s,t,*z[2:])
            a=connect(k,start,entries)
            b=improve(k,start,a,extra)
            y=trace(k,start,a[:400])[1]
            x=trace(k,start,b[:400])[1]
            assert len(x)>=len(y)
            hist[len(y),len(x)]+=1
            first=next((n for n in range(min(len(a),len(b))) if a[n]!=b[n]),400)
            opening[min(first,12)]+=1
            if first==0:out.append([s,t])
    result=dict(outcomes={str(n):v for n,v in hist.items()},prefix=dict(opening),start=out)
    (D/f'cycle{idx}.json').write_text(json.dumps(result),encoding='utf-8')
    print(idx,hist,opening)
if __name__=='__main__':run(6)



