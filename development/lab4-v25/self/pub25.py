from setup25 import *
import coord
from collections import Counter
if __name__=='__main__':
    print('verified',check(),mem(),free_commit(),flush=True)
    packs=('skills','extra10','cycle12','shortcuts24')
    libs=[coord.load_library(BASE/(p+'.npz'))for p in packs]
    for i in range(10):
        k,g=public(i)
        print('\nmap',i,len(k.floor),'bridge',len(k.bridge),flush=True)
        for name,t in zip(packs,libs):
            rows=t.get(g)
            if not rows:continue
            best=max(len(x[1])for x in rows)
            mins=min(x[1][-1]for x in rows if len(x[1])==best)
            print(name,len(rows),dict(Counter(len(x[1])for x in rows)),'best',best,mins,flush=True)
            if i in (7,9):
                row=min((x for x in rows if len(x[1])==best),key=lambda x:x[1][-1])
                print(row[:2],flush=True)

