"""Differential checks over transfer-event expansions and exact planning horizons."""
from paired25 import *
from checkspeed25 import sample_states
import freight24
from collections import Counter
import random
def main():
    variant,which,p=sys.argv[1:4]
    mod=importlib.import_module(variant)
    start=time.perf_counter()
    rng=random.Random(3998867)
    checked=Counter()
    rows=[]
    for j in ranges(which):
        k=core.kitchen(initial(layout(j),0))
        if freight24.kind(k)!=2:continue
        states=list(sample_states(j,k,rng))
        for path in sorted((U/'data').glob(f'{j}-*-2-united24.dat')):
            d=read(path)
            for tr in d['traces']:
                for _ in range(3):states.append(rng.choice(tr)[:6])
        cnt=Counter()
        for z in states:
            for i in (0,1):
                for m in (0,1,2):
                    old=freight24.expand(k,i,z,m)
                    new=mod.expand(k,i,z,m)
                    assert old==new,(j,i,m,z,old,new)
                    cnt['expansions']+=1
                    cnt['actions']+=sum(len(x[2])for x in old)
        for t in range(int(p)):
            z=rng.choice(states)
            i=t%2
            sty=(t+j)%3
            left=(1,5,12,41,80,121,122,122)[t%8]
            a=freight24.search(k,i,z,sty,left,True)
            b=mod.search(k,i,z,sty,left)
            assert a==b,(j,i,sty,z,left,a,b)
            cnt['plans']+=1
            cnt['exact_actions']+=len(a)
        checked.update(cnt)
        rows.append(dict(j=j,**cnt))
        print(j,cnt,mem(),round(time.perf_counter()-start,3),flush=True)
        purge()
        for f in list(vars(mod).values()):
            if hasattr(f,'cache_clear'):f.cache_clear()
    assert checked['plans']
    digest=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
    name=f'checks-{variant}-'+which.replace(':','_').replace(',','_')+'.json'
    (D/name).write_text(json.dumps(dict(module=variant,sha256=digest,totals=dict(checked),details=rows),indent=1),encoding='utf8')
    print(checked,flush=True)
if __name__=='__main__':main()
