"""Verify deterministic movement and turn choices by direct comparison to the teaching policy."""
from bench import *
import weather25 as model
import policy_lib
from collections import Counter
class NoNoise:
    def random(self):return 1.
def main():
    import random
    rng=random.Random(21099819)
    ok=Counter()
    for j in range(20):
        safe()
        spec=map_for(j)
        k=core.kitchen(initial(spec,0))
        states=[]
        ref=samplefile(j,partner(j,'rule'),2,CONTROL)
        if ref.exists():
            for tr in read(ref)['traces']:states.extend(row[:6]for row in tr[::23])
        starts=tuple(k.moves)
        for _ in range(90):
            s,q=rng.sample(starts,2)
            while s//4==q//4 or k.bridge and (s in k.feed)==(q in k.feed):q=rng.choice(starts)
            h,v=rng.choices((1,3,5,9),k=2)
            picks=k.bridge if k.bridge else k.counters
            items=tuple(sorted((c,rng.choice((3,5,9)))for c in rng.sample(picks,rng.randint(0,3))))
            timers=tuple(rng.choices((0,1,2,3,4,5,6,12,15,19,21,22,23),k=2))
            states.append((s,q,h,v,timers,items))
        mismatch=0
        for z in states:
            obs=decode(k,z,20)
            for role in (0,1):
                for m,name in enumerate(STYLES):
                    a=policy_lib.greedy(obs,role,NoNoise(),name)
                    b=model.predict(k,z,role,m)
                    if a!=b:
                        mismatch+=1
                        if mismatch<3:print('mismatch',j,role,name,z,a,b)
                    ok['moves']+=1
        ok['mismatch']+=mismatch
        print(j,dict(ok),guard.mem(),flush=True)
        purge()
    (D/'weathercheck.json').write_text(json.dumps(dict(base=DEFAULT,sha256=sha(D/'weather25.py'),**ok),indent=1),encoding='utf8')
    assert not ok['mismatch']
if __name__=='__main__':main()

