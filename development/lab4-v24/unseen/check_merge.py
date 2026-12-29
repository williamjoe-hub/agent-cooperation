from bench import *
import freight24 as f
from cross import transfer
for j in range(48):
    name=RULES[j%3]
    p=read(trial(j,name,2,'freight24'))
    k=core.kitchen(initial(p['m'],0))
    v='quay24-1' if area(k)==3 and transfer(k) else 'circuit24-1'
    if not trial(j,name,2,v).exists():print(j, 'no file',v);continue
    o=read(trial(j,name,2,v))
    if p['traces']!=o['traces']:
        print(j,f.kind(k),area(k),v,len(k.onions),len(k.plates),len(k.goals),o['scores'],p['scores'])
        for itr,(x,y) in enumerate(zip(o['traces'],p['traces'])):
            diff=next(((t,u,v)for t,(u,v)in enumerate(zip(x,y))if u!=v),None)
            if diff:print('   ',itr,diff)
print('done')
