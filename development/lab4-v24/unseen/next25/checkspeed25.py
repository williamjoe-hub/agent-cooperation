"""Differential checks against the unmodified V22-S expansion and beam."""
from paired25 import *
from cross import Cross, potential, OPTIONS, cached_search
import random
import work13
from collections import Counter

def sample_states(j,k,rng):
    for path in sorted((U/'data').glob(f'{j}-*-2-team.dat')):
        d=read(path)
        for tr in d['traces']:
            for _ in range(5):yield rng.choice(tr)[:6]
    possible=(1,3,5,9)
    poses=tuple(k.moves)
    for _ in range(28):
        s,q=rng.sample(poses,2)
        if s//4==q//4:continue
        h,v=rng.choices(possible,k=2)
        ts=tuple(rng.choices((0,0,1,3,8,15,19,20,21,21,22,23,23),k=2))
        it=tuple(sorted((c,rng.choice(possible[1:]))for c in rng.sample(k.counters,rng.randrange(4))))
        yield s,q,h,v,ts,it

def examine(j,mod,rng,plans):
    k=core.kitchen(initial(layout(j),0))
    assert work13.area(k)>=0
    cnt=Counter()
    states=list(sample_states(j,k,rng))
    for z in states:
        for i in (0,1):
            for stage in (True,False):
                expected=Cross.options17(k,i,stage,z)or(None,)
                got=mod.available(k,z[i],z[i+2],z[3-i],z[4],z[5],stage)
                assert tuple(expected)==got,(j,z,i,expected,got)
                cnt['station_sets']+=1
                for style in range(3):
                    for c in got:
                        orig=Cross.expansion(k,i,style,stage,z,c,22)
                        end,r,seq,changes=mod.leg(k,i,style,stage,z,c)
                        assert end==orig[0] and r==orig[1] and seq==tuple(a for _,a in orig[2]),(j,z,i,style,c,orig,(end,r,seq,changes))
                        assert mod.value(end[4],end[2],end[3],len(end[5]),0)==potential(end)
                        cnt['legs']+=1
                        for t,(u,a)in enumerate(orig[2]):
                            score,progress=mod.clipped(z,changes,t)
                            assert progress==potential(u) and score==sum(x<t for x in orig[3]),(j,z,i,t,score,progress,potential(u))
                            cnt['prefixes']+=1
    for n in range(plans):
        z=rng.choice(states)
        idx=(j+n)%6
        cap,width,cost,pref,terminal,stage=OPTIONS[idx]
        remaining=rng.choice((1,5,17,25,50,cap,cap+1,cap+1))
        args=k,n%2,(j+n//2)%3,z,remaining,cap,width,cost,pref,terminal,stage
        a=cached_search(*args)
        b=mod.solve(*args)
        assert a==b,(j,args[1:],a,b)
        cnt['schedules']+=1
        cnt['exact_actions']+=len(b)
    return cnt

def main():
    module,selection,p=sys.argv[1:4]
    mod=importlib.import_module(module)
    start=time.perf_counter()
    rng=random.Random(91209831)
    totals=Counter()
    details=[]
    for j in ranges(selection):
        result=examine(j,mod,rng,int(p))
        totals.update(result)
        details.append(dict(j=j,**result))
        print(j,result,mem(),round(time.perf_counter()-start,2),flush=True)
        purge()
        for f in list(vars(mod).values()):
            if hasattr(f,'cache_clear'):f.cache_clear()
    print('verified',totals,flush=True)
    name=f'checks-{module}-'+selection.replace(':','_').replace(',','_')+'.json'
    checksum=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
    (D/name).write_text(json.dumps(dict(module=module,sha256=checksum,totals=totals,details=details),indent=1),encoding='utf8')
if __name__=='__main__':main()
