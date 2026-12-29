"""Compare ordinary and indexed robust planners on random legal connected observations."""
from checkspeed25 import sample_states
from paired25 import *
from cross import Cross,potential
from robust import Planner,intent,plan
from collections import Counter
import random
def check(j,k,mod,rng,p):
    counts=Counter()
    states=list(sample_states(j,k,rng))
    for n,z in enumerate(states):
        for i in (0,1):
            stage=True
            sites=Cross.options17(k,i,stage,z)or(None,)
            got=mod.available(k,z[i],z[i+2],z[3-i],z[4],z[5],stage)
            assert tuple(sites)==got
            counts['menus']+=1
            for style in tuple(range(8))+((8+n%6,) if n%6==0 else ()):
                if style<6:
                    b=mod.motion(k,z[1-i],z[i]//4,z[3-i],z[2+i],z[4],z[5],style)
                    assert b==intent(k,z,1-i,style),(j,z,i,style,b,intent(k,z,1-i,style))
                    counts['motion']+=1
                for c in got:
                    end,r,seq,changes=mod.leg(k,i,style,stage,z,c)
                    u,earned,orig=Planner.walk(k,i,style,stage,z,c,22)
                    assert u==end and earned==r and tuple(a for _,a in orig)==seq,(j,style,i,z,c,u,earned,orig,end,r,seq)
                    counts['legs']+=1
                    n_out=0
                    for t,(w,a)in enumerate(orig):
                        score,val=mod.clipped(z,changes,t)
                        assert score==n_out and val==potential(w),(j,style,z,t,w,changes,n_out,val)
                        b=intent(k,w,1-i,style)
                        nxt,delta=step(k,w,*((b,a)if i else(a,b)))
                        assert nxt==(orig[t+1][0]if t+1<len(orig)else u)
                        n_out+=delta
                        counts['prefixes']+=1
    for t in range(p):
        z=rng.choice(states)
        style=(j+t)%14
        left=rng.choice((1,5,11,21,36,59,67,68,68,68))
        a=plan(k,t%2,z,style,left,67,8,True)
        b=mod.solve(k,t%2,style,z,left,67,8,.026,.003,.84,True)
        assert a==b,(j,t,z,style,left,a,b)
        counts['plans']+=1
        counts['exact_actions']+=len(a)
    return counts

def main():
    variant,selection,p=sys.argv[1:4]
    mod=importlib.import_module(variant)
    totals=Counter()
    details=[]
    rng=random.Random(49357)
    start=time.perf_counter()
    for j in ranges(selection):
        k=core.kitchen(initial(layout(j),0))
        row=check(j,k,mod,rng,int(p))
        totals.update(row)
        details.append(dict(j=j,**row))
        print(j,row,mem(),round(time.perf_counter()-start,3),flush=True)
        purge()
        for f in vars(mod).values():
            if hasattr(f,'cache_clear'):f.cache_clear()
    print('totals',totals,flush=True)
    name=f'checks-{variant}-'+selection.replace(':','_').replace(',','_')+'.json'
    sha=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
    (D/name).write_text(json.dumps(dict(module=variant,sha256=sha,totals=totals,details=details),indent=1),encoding='utf8')
if __name__=='__main__':main()
