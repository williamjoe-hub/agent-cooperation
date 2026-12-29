from analyze import *
from terrain22 import Watch
from collections import Counter
for v,r,j,a in records():
 if j==0:print(v['fam'][:3],v['seed'],v['who'][:3],end=' ')
 w=Watch()
 k=type('P',(),{'moves':{}})
 calls=Counter()
 for step,z in enumerate(r['trace']):
    w.observe(k,z,r['role'])
    for val in [12,18,24,30,36,42,48,54,60,90]:
        if w.flat>=val:calls['f']=max(calls['f'],val)
        if w.hand>=val:calls['h']=max(calls['h'],val)
        if w.waste>=val:calls['w']=max(calls['w'],val)
    calls['s']=max(calls['s'],w.stuck)
 print(f"{r['score']}:{calls['f']}/{calls['h']}/{calls['s']}/{calls['w']}",end=' ')
 if j==v['num']*2-1:print()
